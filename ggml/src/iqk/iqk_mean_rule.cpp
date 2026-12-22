//
// The mean-input rule: a post-pass on rows already quantized by ggml_quantize_chunk.
//
// For a row w of a weight matrix and the inputs a that reach it, the expected squared output error is
//     E[(d . a)^2] = sum_j var_j d_j^2 + (d . mu)^2,        d = dequant(w) - w
// (input covariance between columns ignored), with mu_j = E[a_j] and var_j = E[a_j^2] - mu_j^2. The quantizers
// minimize sum_j E[a_j^2] d_j^2 and never look at the cross term (d . mu): the part of the error that points along
// the mean input, a constant shift of the output for every token. After the quantizer has run, this pass moves a few
// codes per row (in increasing order of added variance error per unit of offset removed) until that offset is gone
// or the next move would cost more than it removes. Block scales, row scales and table choices are not touched, so
// the result is a standard block of its type.
//
// IQ2_K, IQ2_KS, IQ3_KS, IQ4_KS: a weight moves one level within its block.
// IQ2_KL: a pair of weights takes any of its 32 pair codes.
// IQ2_S: the signs of exact zeros are chosen first (either sign costs the same squared error), then grid neighbours
//        and sign flips.
// IQ3_KT: the signs of exact zeros only.
// IQ2_KT: each row is quantized again toward targets shifted along mu / w and keeps the best of four results.
//

#include "ggml-quants.h"
#include "ggml-impl.h"
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "iqk_quantize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

static_assert(sizeof(block_iq2_s)  == 82,  "block_iq2_s");
static_assert(sizeof(block_iq2_k)  == 76,  "block_iq2_k");
static_assert(sizeof(block_iq2_ks) == 70,  "block_iq2_ks");
static_assert(sizeof(block_iq2_kl) == 86,  "block_iq2_kl");
static_assert(sizeof(block_iq3_ks) == 102, "block_iq3_ks");
static_assert(sizeof(block_iq4_ks) == 136, "block_iq4_ks");
static_assert(sizeof(block_iq3_kt) == 100, "block_iq3_kt");

namespace {

constexpr int kPasses = 3;

typedef void (*deq_fn)(const void *, float *, int64_t);

deq_fn get_dequant(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:  return (deq_fn) dequantize_row_iq2_s;
        case GGML_TYPE_IQ2_K:  return (deq_fn) dequantize_row_iq2_k;
        case GGML_TYPE_IQ2_KS: return (deq_fn) dequantize_row_iq2_ks;
        case GGML_TYPE_IQ2_KL: return (deq_fn) dequantize_row_iq2_kl;
        case GGML_TYPE_IQ3_KS: return (deq_fn) dequantize_row_iq3_ks;
        case GGML_TYPE_IQ4_KS: return (deq_fn) dequantize_row_iq4_ks;
        case GGML_TYPE_IQ3_KT: return (deq_fn) dequantize_row_iq3_kt;
        case GGML_TYPE_IQ2_KT: return (deq_fn) dequantize_row_iq2_kt;
        default: return nullptr;
    }
}

float f16_to_f32(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (m | 0x400), e - 25);
    return s ? -v : v;
}

// pairwise summation in the order numpy uses for a contiguous float64 vector
double pairwise_sum(const double * a, int64_t n) {
    if (n < 8) {
        double res = 0.;
        for (int64_t i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        int64_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// Units with a candidate move (dv finite, c against R) are taken in increasing dv / |c| (ties: unit order); the row
// keeps the prefix that minimizes sum dv + (R + sum c)^2 (the first minimum). With A the offset left in R's direction
// and r_i the ratios in order, the step of the objective is |c_i| (r_i - 2 A_{i-1} + |c_i|) and r_i - 2 A_{i-1} only
// grows, so once it is positive no later prefix can be a new minimum: the scan stops there (with a margin well above
// the rounding of the sums).
struct Prefix {
    std::vector<int> idx, order;
    std::vector<double> ratio;
};

int prefix_select(int64_t U, const double * dv, const double * c, double R, Prefix & P, uint8_t * take) {
    P.idx.clear();
    P.ratio.resize(U);
    double sdv = 0., sc = 0.;
    for (int64_t u = 0; u < U; u++) {
        take[u] = 0;
        if (std::isfinite(dv[u]) && c[u] * R < 0) {
            P.ratio[u] = dv[u] / std::fabs(c[u]);
            P.idx.push_back((int) u);
            sdv += std::fabs(dv[u]);
            sc += std::fabs(c[u]);
        }
    }
    if (P.idx.empty()) return 0;
    const double * ratio = P.ratio.data();
    auto before = [ratio](int a, int b) { return ratio[a] < ratio[b] || (!(ratio[b] < ratio[a]) && a < b); };
    auto after = [&before](int a, int b) { return before(b, a); };
    const double sR = R > 0 ? 1.0 : -1.0;
    const double scale = sdv + (std::fabs(R) + sc) * (std::fabs(R) + sc);
    const double margin = 1e-9 * scale, gscale = 2.0 * (std::fabs(R) + sc);
    std::make_heap(P.idx.begin(), P.idx.end(), after);
    double best = R * R, cdv = 0., cc = 0.;
    size_t m = 0, end = P.idx.size();
    bool rising = false;
    P.order.clear();
    for (size_t i = 0; i < P.idx.size(); i++) {
        std::pop_heap(P.idx.begin(), P.idx.begin() + end, after);
        const int u = P.idx[--end];
        P.order.push_back(u);
        if (!rising && ratio[u] - 2.0 * sR * (R + cc) > 1e-9 * (std::fabs(ratio[u]) + gscale)) rising = true;
        cdv += dv[u];
        cc += c[u];
        const double t = R + cc;
        const double F = cdv + t * t;
        if (F < best) { best = F; m = i + 1; }
        else if (rising && F - best > margin) break;
    }
    for (size_t j = 0; j < m; j++) take[P.order[j]] = 1;
    return (int) m;
}

// ---------------------------------------------------------------- IQ2_K, IQ2_KS, IQ3_KS, IQ4_KS: one code per weight
struct PWLayout {
    int hdr, bb, L, nsub, nbits;
    bool hasH;
    uint16_t lb[256], hb[256];
    uint8_t ls[256], hs[256], sub[256];
};

bool make_layout(ggml_type type, PWLayout & P) {
    P.hasH = false;
    for (int w = 0; w < 256; w++) {
        P.hb[w] = 0; P.hs[w] = 0;
        if (type == GGML_TYPE_IQ2_KS) {
            const int ib64 = w / 64, h = (w % 64) / 32, j = w % 32;
            P.lb[w] = 6 + (ib64 / 2) * 32 + j; P.ls[w] = 4 * (ib64 % 2) + 2 * h; P.sub[w] = w / 32;
            P.hdr = 2; P.bb = 70; P.L = 4; P.nsub = 8; P.nbits = 2;
        } else if (type == GGML_TYPE_IQ2_K) {
            const int ib32 = w / 32, r = w % 32, h = r / 16, j = r % 16;
            P.lb[w] = 12 + (ib32 / 4) * 32 + 16 * h + j; P.ls[w] = 2 * (ib32 % 4); P.sub[w] = w / 16;
            P.hdr = 0; P.bb = 76; P.L = 4; P.nsub = 16; P.nbits = 2;
        } else if (type == GGML_TYPE_IQ3_KS) {
            const int b = w / 32, j = w % 32;
            P.lb[w] = 6 + 32 * (b / 4) + j; P.ls[w] = 2 * (b % 4); P.hb[w] = 70 + j; P.hs[w] = b; P.sub[w] = b;
            P.hdr = 2; P.bb = 102; P.L = 8; P.nsub = 8; P.nbits = 2; P.hasH = true;
        } else if (type == GGML_TYPE_IQ4_KS) {
            const int ib = w / 32, r = w % 32, h = r / 16, j = r % 16;
            P.lb[w] = 8 + 16 * ib + j; P.ls[w] = 4 * h; P.sub[w] = ib;
            P.hdr = 4; P.bb = 136; P.L = 16; P.nsub = 8; P.nbits = 4;
        } else {
            return false;
        }
    }
    return true;
}

// the levels [nsub][L] of one block, computed as the dequantizer does
void block_levels(ggml_type type, const uint8_t * row, const uint8_t * B, float * lev) {
    if (type == GGML_TYPE_IQ2_KS) {
        uint16_t h16; std::memcpy(&h16, row, 2);
        const float d = f16_to_f32(h16);
        const int extra = B[0] | (B[1] << 8);
        for (int s = 0; s < 8; s++) {
            const int ib64 = s / 2, h = s % 2;
            const int nib = (B[2 + ib64] >> (4 * h)) & 0xF;
            const int hi = (extra >> (8 + s)) & 1;
            const float dl = d * (float) ((nib | (hi << 4)) - 16);
            const int8_t * tab = ((extra >> s) & 1) ? iq2nl_values + 4 : iq2nl_values;
            for (int i = 0; i < 4; i++) lev[s * 4 + i] = dl * (float) tab[i];
        }
    } else if (type == GGML_TYPE_IQ2_K) {
        uint16_t h16; std::memcpy(&h16, B, 2);
        const float d = f16_to_f32(h16);
        const int extra = B[2] | (B[3] << 8);
        for (int s = 0; s < 16; s++) {
            const int ib32 = s / 2, h = s % 2;
            const int nib = (B[4 + ib32] >> (4 * h)) & 0xF;
            const float dl = d * (float) (nib - 8);
            const int8_t * tab = ((extra >> s) & 1) ? iq2nl_values + 4 : iq2nl_values;
            for (int i = 0; i < 4; i++) lev[s * 4 + i] = dl * (float) tab[i];
        }
    } else if (type == GGML_TYPE_IQ3_KS) {
        uint16_t h16; std::memcpy(&h16, row, 2);
        const float d = f16_to_f32(h16);
        const int extra = B[0] | (B[1] << 8);
        for (int b = 0; b < 8; b++) {
            const int nib = (B[2 + (b % 4)] >> (4 * (b / 4))) & 0xF;
            const int hi = (extra >> b) & 1;
            const float dl = d * (float) ((nib | (hi << 4)) - 16);
            const int8_t * tab = iq3nl_values + 8 * ((extra >> (8 + b)) & 1);
            for (int i = 0; i < 8; i++) lev[b * 8 + i] = dl * (float) tab[i];
        }
    } else if (type == GGML_TYPE_IQ4_KS) {
        float d; std::memcpy(&d, row, 4);
        for (int ib = 0; ib < 8; ib++) {
            const int sc = B[ib];
            const float dl = d * (float) ((sc & 254) - 127);
            const int8_t * tab = iq4k_values + 16 * (sc & 1);
            for (int i = 0; i < 16; i++) lev[ib * 16 + i] = dl * (float) tab[i];
        }
    }
}

struct Scratch {
    std::vector<float> lev;
    std::vector<int> levidx, q, qa;
    std::vector<double> y, d, prod, dv, c, kc, kq, kcmin;
    std::vector<int> kbn, kbp;
    std::vector<uint8_t> take;
    Prefix P;
};

int64_t rule_perweight_row(const PWLayout & P, ggml_type type, uint8_t * row, int64_t k, const double * x, const double * var,
                           const double * mu, Scratch & S, float * ypred, const float * ylib, bool * parse_ok) {
    const int64_t nblk = k / 256;
    const int L = P.L;
    S.lev.resize(nblk * P.nsub * L);
    S.levidx.resize(k); S.q.resize(k); S.qa.resize(k);
    S.y.resize(k); S.d.resize(k); S.dv.resize(k); S.c.resize(k); S.take.resize(k);
    const int mask = (1 << P.nbits) - 1;
    for (int64_t b = 0; b < nblk; b++) {
        const uint8_t * B = row + P.hdr + b * P.bb;
        block_levels(type, row, B, S.lev.data() + b * P.nsub * L);
        for (int w = 0; w < 256; w++) {
            int qv = (B[P.lb[w]] >> P.ls[w]) & mask;
            if (P.hasH) qv |= ((B[P.hb[w]] >> P.hs[w]) & 1) << P.nbits;
            S.q[b * 256 + w] = qv;
            S.levidx[b * 256 + w] = (int) ((b * P.nsub + P.sub[w]) * L);
        }
    }
    const float * lev = S.lev.data();
    bool ok = true;
    for (int64_t j = 0; j < k && ok; j++) ok = lev[S.levidx[j] + S.q[j]] == ylib[j];
    *parse_ok = ok;
    if (!ok) return 0;
    int64_t moves = 0;
    for (int pass = 0; pass < kPasses; pass++) {
        double R = 0.;
        for (int64_t j = 0; j < k; j++) {
            S.y[j] = (double) lev[S.levidx[j] + S.q[j]];
            S.d[j] = S.y[j] - x[j];
            R += S.d[j] * mu[j];
        }
        for (int64_t j = 0; j < k; j++) {
            double bdv = NAN, bc = 0.;
            int bq = S.q[j];
            const double y = S.y[j], d = S.d[j];
            for (int step = -1; step <= 1; step += 2) {
                const int q2 = S.q[j] + step;
                const bool valid = q2 >= 0 && q2 < L;
                const int qc = q2 < 0 ? 0 : q2 > L - 1 ? L - 1 : q2;
                const double dy = (double) lev[S.levidx[j] + qc] - y;
                const double dv = var[j] * (2 * d * dy + dy * dy);
                const double c = mu[j] * dy;
                const bool good = valid && (c * R < 0);
                if (good && (std::isnan(bdv) || dv / std::max(std::fabs(c), 1e-300) < bdv / std::max(std::fabs(bc), 1e-300))) {
                    bdv = dv; bc = c; bq = q2;
                }
            }
            S.dv[j] = bdv; S.c[j] = bc; S.qa[j] = bq;
        }
        const int m = prefix_select(k, S.dv.data(), S.c.data(), R, S.P, S.take.data());
        if (m == 0) break;
        moves += m;
        for (int64_t j = 0; j < k; j++) if (S.take[j]) S.q[j] = S.qa[j];
    }
    for (int64_t b = 0; b < nblk; b++) {
        uint8_t * B = row + P.hdr + b * P.bb;
        for (int w = 0; w < 256; w++) {
            const int qv = S.q[b * 256 + w];
            B[P.lb[w]] = (uint8_t) ((B[P.lb[w]] & ~(mask << P.ls[w])) | ((qv & mask) << P.ls[w]));
            if (P.hasH) B[P.hb[w]] = (uint8_t) ((B[P.hb[w]] & ~(1 << P.hs[w])) | (((qv >> P.nbits) & 1) << P.hs[w]));
        }
    }
    for (int64_t j = 0; j < k; j++) ypred[j] = lev[S.levidx[j] + S.q[j]];
    return moves;
}

// ---------------------------------------------------------------- IQ2_KL: one 5-bit code per pair of weights
struct KLPair { int lb, ls, hb, hs, sub, w0; };

struct KLTables {
    KLPair P[128];
    float V[32][2];
    KLTables() {
        for (int p = 0; p < 128; p++) {
            const int ib64 = p / 32, r = p % 32, h = r / 16, j = r % 16;
            P[p] = {6 + 16 * ib64 + j, 4 * h, 70 + j, 2 * ib64 + h, 2 * ib64 + h, ib64 * 64 + 32 * h + 2 * j};
        }
        for (int c = 0; c < 32; c++) {
            const uint16_t v = iq2kl_values[c];
            V[c][0] = (float) (int8_t) (v & 0xff);
            V[c][1] = (float) (int8_t) (v >> 8);
        }
    }
};

const KLTables & kl_tables() {
    static const KLTables t;
    return t;
}

int64_t rule_kl_row(uint8_t * row, int64_t k, const double * x, const double * var, const double * mu,
                    Scratch & S, float * ypred, const float * ylib, bool * parse_ok) {
    const KLTables & T = kl_tables();
    const int64_t nblk = k / 256, U = nblk * 128;
    uint16_t h16; std::memcpy(&h16, row, 2);
    const float d = f16_to_f32(h16);
    S.lev.resize(U * 64);
    S.q.resize(U); S.qa.resize(U);
    S.prod.resize(2 * U); S.dv.resize(U); S.c.resize(U); S.take.resize(U);
    S.y.resize(2 * U); S.d.resize(2 * U); S.kc.resize(U * 32); S.kq.resize(U * 32);
    S.kbn.resize(U); S.kbp.resize(U); S.kcmin.resize(U);
    for (int64_t b = 0; b < nblk; b++) {
        const uint8_t * B = row + 2 + b * 86;
        const int sh = B[0] | (B[1] << 8);
        float dls[8];
        for (int s = 0; s < 8; s++) {
            const int ib = s / 2;
            const int nib = (B[2 + (s % 4)] >> (4 * (ib / 2))) & 0xF;
            const int hi = (sh >> (2 * s)) & 3;
            dls[s] = d * (float) ((nib | (hi << 4)) - 32);
        }
        for (int p = 0; p < 128; p++) {
            const KLPair & K = T.P[p];
            S.q[b * 128 + p] = ((B[K.lb] >> K.ls) & 0xF) | (((B[K.hb] >> K.hs) & 1) << 4);
            float * lv = S.lev.data() + (b * 128 + p) * 64;
            for (int c = 0; c < 32; c++) {
                lv[2 * c] = dls[K.sub] * T.V[c][0];
                lv[2 * c + 1] = dls[K.sub] * T.V[c][1];
            }
        }
    }
    bool ok = true;
    for (int64_t u = 0; u < U && ok; u++) {
        const float * lv = S.lev.data() + u * 64 + 2 * S.q[u];
        const int64_t w = (u / 128) * 256 + T.P[u % 128].w0;
        ok = lv[0] == ylib[w] && lv[1] == ylib[w + 1];
    }
    *parse_ok = ok;
    if (!ok) return 0;
    int64_t moves = 0;
    for (int pass = 0; pass < kPasses; pass++) {
        for (int64_t u = 0; u < U; u++) {
            const float * lv = S.lev.data() + u * 64 + 2 * S.q[u];
            const int64_t w = (u / 128) * 256 + T.P[u % 128].w0;
            for (int t = 0; t < 2; t++) {
                S.y[2 * u + t] = (double) lv[t];
                S.d[2 * u + t] = S.y[2 * u + t] - x[w + t];
                S.prod[2 * u + t] = S.d[2 * u + t] * mu[w + t];
            }
        }
        const double R = pairwise_sum(S.prod.data(), 2 * U);
        for (int64_t u = 0; u < U; u++) {
            const float * lv = S.lev.data() + u * 64;
            const int64_t w = (u / 128) * 256 + T.P[u % 128].w0;
            const double y0 = S.y[2 * u], y1 = S.y[2 * u + 1], d0 = S.d[2 * u], d1 = S.d[2 * u + 1];
            const double V0 = var[w], V1 = var[w + 1], M0 = mu[w], M1 = mu[w + 1];
            double * kc = S.kc.data() + u * 32, * kq = S.kq.data() + u * 32;
            if (pass == 0 || S.take[u]) {
                // a pair's 32 candidates depend on its own values only: recomputed when its code has changed
                double dvv[32];
                for (int c = 0; c < 32; c++) {
                    const double dy0 = (double) lv[2 * c] - y0, dy1 = (double) lv[2 * c + 1] - y1;
                    dvv[c] = V0 * (2 * d0 * dy0 + dy0 * dy0) + V1 * (2 * d1 * dy1 + dy1 * dy1);
                    kc[c] = M0 * dy0 + M1 * dy1;
                }
                for (int c = 0; c < 32; c++) kq[c] = dvv[c] / std::fabs(kc[c]);
                double bn = INFINITY, bp = INFINITY, cmin = INFINITY;
                int in = -1, ip = -1;
                for (int c = 0; c < 32; c++) {
                    if (kc[c] < 0 && kq[c] < bn) { bn = kq[c]; in = c; }
                    if (kc[c] > 0 && kq[c] < bp) { bp = kq[c]; ip = c; }
                    if (kc[c] != 0) cmin = std::min(cmin, std::fabs(kc[c]));
                }
                S.kbn[u] = in; S.kbp[u] = ip; S.kcmin[u] = cmin;
            }
            double best = INFINITY;
            int bi = 0;
            if (S.kcmin[u] * std::fabs(R) > 1e-290) {
                const int b2 = R > 0 ? S.kbn[u] : S.kbp[u];
                if (b2 >= 0) { best = kq[b2]; bi = b2; }
            } else {
                for (int c = 0; c < 32; c++) {
                    const double r = (kc[c] * R < 0) ? kq[c] : INFINITY;
                    if (r < best) { best = r; bi = c; }
                }
            }
            if (std::isfinite(best)) {
                const double dy0 = (double) lv[2 * bi] - y0, dy1 = (double) lv[2 * bi + 1] - y1;
                S.dv[u] = V0 * (2 * d0 * dy0 + dy0 * dy0) + V1 * (2 * d1 * dy1 + dy1 * dy1);
                S.c[u] = kc[bi];
                S.qa[u] = bi;
            } else {
                S.dv[u] = NAN; S.c[u] = 0.; S.qa[u] = S.q[u];
            }
        }
        const int m = prefix_select(U, S.dv.data(), S.c.data(), R, S.P, S.take.data());
        if (m == 0) break;
        moves += m;
        for (int64_t u = 0; u < U; u++) if (S.take[u]) S.q[u] = S.qa[u];
    }
    for (int64_t b = 0; b < nblk; b++) {
        uint8_t * B = row + 2 + b * 86;
        for (int p = 0; p < 128; p++) {
            const KLPair & K = T.P[p];
            const int qv = S.q[b * 128 + p];
            B[K.lb] = (uint8_t) ((B[K.lb] & ~(0xF << K.ls)) | ((qv & 0xF) << K.ls));
            B[K.hb] = (uint8_t) ((B[K.hb] & ~(1 << K.hs)) | (((qv >> 4) & 1) << K.hs));
        }
    }
    for (int64_t u = 0; u < U; u++) {
        const float * lv = S.lev.data() + u * 64 + 2 * S.q[u];
        const int64_t w = (u / 128) * 256 + T.P[u % 128].w0;
        ypred[w] = lv[0]; ypred[w + 1] = lv[1];
    }
    return moves;
}

// ---------------------------------------------------------------- IQ2_S: grid index per 8 weights + free sign bits
// Candidates of a group of 8: one weight one magnitude level down or up (a grid neighbour), or one sign flip.
struct S2Tables {
    uint8_t mag[1024][8];
    int16_t nb[1024][8][2];
    S2Tables() {
        auto lvl = [](int v) { return v == 8 ? 0 : v == 25 ? 1 : 2; };
        std::vector<int> key(6561, -1);
        for (int e = 0; e < 1024; e++) {
            int t = 0;
            for (int p = 0; p < 8; p++) {
                mag[e][p] = (uint8_t) ((iq2s_grid[e] >> (8 * p)) & 0xff);
                t = t * 3 + lvl(mag[e][p]);
            }
            key[t] = e;
        }
        for (int e = 0; e < 1024; e++) {
            for (int p = 0; p < 8; p++) {
                for (int s = 0; s < 2; s++) {
                    int u[8];
                    for (int i = 0; i < 8; i++) u[i] = lvl(mag[e][i]);
                    u[p] += s ? 1 : -1;
                    nb[e][p][s] = -1;
                    if (u[p] >= 0 && u[p] <= 2) {
                        int t = 0;
                        for (int i = 0; i < 8; i++) t = t * 3 + u[i];
                        nb[e][p][s] = (int16_t) key[t];
                    }
                }
            }
        }
    }
};

const S2Tables & s2_tables() {
    static const S2Tables t;
    return t;
}

struct S2 {
    std::vector<int> idx;
    std::vector<uint8_t> neg, mv;
    std::vector<float> dl;
};

void iq2s_parse(const uint8_t * row, int64_t k, S2 & G) {
    const int64_t nblk = k / 256, U = nblk * 32;
    G.idx.resize(U); G.neg.resize(U); G.dl.resize(U); G.mv.resize(U);
    for (int64_t b = 0; b < nblk; b++) {
        const uint8_t * B = row + b * 82;
        uint16_t h16; std::memcpy(&h16, B, 2);
        const float d = f16_to_f32(h16);
        for (int g = 0; g < 32; g++) {
            const int ib32 = g / 4, l = g % 4;
            G.idx[b * 32 + g] = B[2 + g] | (((B[66 + ib32] >> (2 * l)) & 3) << 8);
            const int nib = (B[74 + ib32] >> (4 * (l / 2))) & 0xF;
            G.dl[b * 32 + g] = (d * (float) (0.5 + nib)) * 0.25f;
            G.neg[b * 32 + g] = B[34 + g];
        }
    }
}

void iq2s_values(const S2 & G, int64_t k, float * y) {
    const S2Tables & T = s2_tables();
    for (int64_t u = 0; u < k / 8; u++)
        for (int p = 0; p < 8; p++)
            y[u * 8 + p] = (G.dl[u] * (float) T.mag[G.idx[u]][p]) * (((G.neg[u] >> p) & 1) ? -1.f : 1.f);
}

void iq2s_write(uint8_t * row, int64_t k, const S2 & G) {
    const int64_t nblk = k / 256;
    for (int64_t b = 0; b < nblk; b++) {
        uint8_t * B = row + b * 82;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            int qh = 0;
            for (int l = 0; l < 4; l++) qh |= ((G.idx[b * 32 + ib32 * 4 + l] >> 8) & 3) << (2 * l);
            B[66 + ib32] = (uint8_t) qh;
        }
        for (int g = 0; g < 32; g++) {
            B[2 + g] = (uint8_t) (G.idx[b * 32 + g] & 0xff);
            B[34 + g] = G.neg[b * 32 + g];
        }
    }
}

int64_t rule_iq2s_row(S2 & G, int64_t k, const double * x, const double * var, const double * mu, Scratch & S) {
    const S2Tables & T = s2_tables();
    const int64_t U = k / 8;
    S.y.resize(k); S.d.resize(k); S.prod.resize(k); S.dv.resize(U); S.c.resize(U); S.take.resize(U);
    int64_t moves = 0;
    for (int pass = 0; pass < kPasses; pass++) {
        for (int64_t u = 0; u < U; u++) {
            const double dl = (double) G.dl[u];
            for (int p = 0; p < 8; p++) {
                const int64_t j = u * 8 + p;
                const double sgn = ((G.neg[u] >> p) & 1) ? -1.0 : 1.0;
                S.y[j] = dl * (double) T.mag[G.idx[u]][p] * sgn;
                S.d[j] = S.y[j] - x[j];
                S.prod[j] = S.d[j] * mu[j];
            }
        }
        const double R = pairwise_sum(S.prod.data(), k);
        for (int64_t u = 0; u < U; u++) {
            const double dl = (double) G.dl[u];
            const int e = G.idx[u];
            double best = INFINITY, bdv = 0., bc = 0.;
            int bi = 0;
            for (int cand = 0; cand < 24; cand++) {
                const int kind = cand / 8, p = cand % 8;
                const int64_t j = u * 8 + p;
                const double sgn = ((G.neg[u] >> p) & 1) ? -1.0 : 1.0;
                const double mag = (double) T.mag[e][p];
                double dy;
                if (kind < 2) {
                    const int nb = T.nb[e][p][kind];
                    if (nb < 0) continue;
                    dy = dl * ((double) T.mag[nb][p] - mag) * sgn;
                } else {
                    dy = -2.0 * S.y[j];
                }
                const double dv = var[j] * (2 * S.d[j] * dy + dy * dy);
                const double c = mu[j] * dy;
                const double ratio = (std::isfinite(dv) && c * R < 0) ? dv / std::fabs(c) : INFINITY;
                if (ratio < best) { best = ratio; bi = cand; bdv = dv; bc = c; }
            }
            if (std::isfinite(best)) { S.dv[u] = bdv; S.c[u] = bc; G.mv[u] = (uint8_t) bi; }
            else { S.dv[u] = NAN; S.c[u] = 0.; G.mv[u] = 0; }
        }
        const int m = prefix_select(U, S.dv.data(), S.c.data(), R, S.P, S.take.data());
        if (m == 0) break;
        moves += m;
        for (int64_t u = 0; u < U; u++) {
            if (!S.take[u]) continue;
            const int kind = G.mv[u] / 8, p = G.mv[u] % 8;
            if (kind < 2) G.idx[u] = T.nb[G.idx[u]][p][kind];
            else G.neg[u] ^= (uint8_t) (1 << p);
        }
    }
    return moves;
}

// ---------------------------------------------------------------- signs of exact zeros (IQ2_S, IQ3_KT)
// Either sign of a source zero costs the same squared error; the signs are chosen to cancel the row's error along mu:
// greedy in decreasing |v mu|, then two sweeps of single flips. A zero whose column mean is 0, or whose decoded value
// is 0, keeps the sign the quantizer gave it (neg0). y_pos: the decode with every zero positive.
struct SZ {
    std::vector<int> cols, ord;
    std::vector<double> cc, key, t;
};

void steer_row(const float * y_pos, const uint8_t * zero, const uint8_t * neg0, const double * x, const double * mu,
               int64_t k, uint8_t * negz, SZ & Z) {
    double R = 0.;
    for (int64_t j = 0; j < k; j++) {
        const double e = zero[j] ? 0.0 : (double) y_pos[j] - x[j];
        R += e * mu[j];
    }
    Z.cols.clear();
    for (int64_t j = 0; j < k; j++) {
        negz[j] = 0;
        if (!zero[j]) continue;
        if (mu[j] != 0 && y_pos[j] != 0) Z.cols.push_back((int) j);
        else negz[j] = neg0[j];
    }
    const size_t n = Z.cols.size();
    if (n == 0) return;
    Z.cc.resize(n); Z.key.resize(n); Z.t.resize(n); Z.ord.resize(n);
    for (size_t z = 0; z < n; z++) {
        const int j = Z.cols[z];
        Z.cc[z] = (double) std::fabs(y_pos[j]) * mu[j];
        Z.key[z] = -(Z.cc[z] * Z.cc[z]);
        Z.ord[z] = (int) z;
    }
    const double * key = Z.key.data();
    std::stable_sort(Z.ord.begin(), Z.ord.end(), [key](int a, int b) { return key[a] < key[b]; });
    for (size_t i = 0; i < n; i++) {
        const double c = Z.cc[Z.ord[i]];
        const double tz = (R * c > 0) ? -1.0 : 1.0;
        R += tz * c;
        Z.t[i] = tz;
    }
    for (int sweep = 0; sweep < 2; sweep++) {
        for (size_t i = 0; i < n; i++) {
            const double c = Z.cc[Z.ord[i]];
            const double tz = Z.t[i];
            if (tz * (R * c) > c * c) {
                R -= (2.0 * tz) * c;
                Z.t[i] = -tz;
            }
        }
    }
    for (size_t i = 0; i < n; i++) if (Z.t[i] < 0) negz[Z.cols[Z.ord[i]]] = 1;
}

// ---------------------------------------------------------------- IQ2_KT: re-quantization toward shifted targets
double row_objective(const float * y, const double * x, const double * var, const double * mu, int64_t k) {
    double vp = 0., R = 0.;
    for (int64_t j = 0; j < k; j++) {
        const double d = (double) y[j] - x[j];
        vp += var[j] * d * d;
        R += d * mu[j];
    }
    return vp + R * R;
}

double row_offset(const float * y, const double * x, const double * mu, int64_t k) {
    double R = 0.;
    for (int64_t j = 0; j < k; j++) R += ((double) y[j] - x[j]) * mu[j];
    return R;
}

int64_t rule_iq2_kt(const float * src, uint8_t * dst, int64_t nrows, int64_t k, const float * imatrix,
                    const double * var, const double * mu) {
    constexpr double kSigma2Scale = 1.5;
    const size_t rb = ggml_row_size(GGML_TYPE_IQ2_KT, k);
    std::vector<double> x(nrows * k), g(nrows * k), lam0(nrows), R0(nrows), best_f(nrows), mrow(nrows), wtmp(k);
    std::vector<float> xs(nrows * k), y(k);
    std::vector<uint8_t> cand(nrows * rb), changed(nrows, 0);
    for (int64_t r = 0; r < nrows; r++) {
        const float * xr = src + r * k;
        double * x64 = x.data() + r * k;
        double s2 = 0.;
        for (int64_t j = 0; j < k; j++) { x64[j] = (double) xr[j]; s2 += x64[j] * x64[j]; }
        s2 = kSigma2Scale * s2 / (double) k;
        dequantize_row_iq2_kt((const block_iq2_kt *) (dst + r * rb), y.data(), k);
        best_f[r] = row_objective(y.data(), x64, var, mu, k);
        R0[r] = row_offset(y.data(), x64, mu, k);
        for (int64_t j = 0; j < k; j++) wtmp[j] = (double) imatrix[j] * std::sqrt(s2 + x64[j] * x64[j]);
        std::vector<double> sorted(wtmp);
        const int64_t h = k / 2;
        std::nth_element(sorted.begin(), sorted.begin() + h, sorted.end());
        double med = sorted[h];
        if (k % 2 == 0) med = 0.5 * (med + *std::max_element(sorted.begin(), sorted.begin() + h));
        double S = 0.;
        for (int64_t j = 0; j < k; j++) {
            const double w = std::max(wtmp[j], 1e-6 * med);
            g[r * k + j] = mu[j] / w;
            S += g[r * k + j] * mu[j];
        }
        lam0[r] = S > 0 ? R0[r] / S : 0.0;
    }
    int64_t nchanged = 0;
    // one candidate: every row quantized toward x - m_r lambda0_r g_r; a row keeps it if the objective drops
    auto try_shift = [&](std::vector<double> & Rout) {
        for (int64_t r = 0; r < nrows; r++)
            for (int64_t j = 0; j < k; j++)
                xs[r * k + j] = (float) (x[r * k + j] - (mrow[r] * lam0[r]) * g[r * k + j]);
        quantize_iq2_kt(xs.data(), cand.data(), nrows, k, imatrix, nullptr);
        for (int64_t r = 0; r < nrows; r++) {
            const uint8_t * b = cand.data() + r * rb;
            dequantize_row_iq2_kt((const block_iq2_kt *) b, y.data(), k);
            const double f = row_objective(y.data(), x.data() + r * k, var, mu, k);
            if (f < best_f[r]) {
                best_f[r] = f;
                std::memcpy(dst + r * rb, b, rb);
                if (!changed[r]) { changed[r] = 1; nchanged++; }
            }
            Rout[r] = row_offset(y.data(), x.data() + r * k, mu, k);
        }
    };
    // a probe at half the shift measures how each row follows its target, then two shifts aimed at zero offset
    std::vector<double> R1(nrows), Rt(nrows), mstar(nrows);
    constexpr double kProbe = 0.5;
    std::fill(mrow.begin(), mrow.end(), kProbe);
    try_shift(R1);
    for (int64_t r = 0; r < nrows; r++) {
        const double a = std::fabs(R0[r]) > 0 ? (R0[r] - R1[r]) / (kProbe * R0[r]) : 0.0;
        mstar[r] = a > 0.02 ? 1.0 / std::min(std::max(a, 0.02), 50.0) : 1.0;
    }
    for (double f : {0.6, 1.0}) {
        for (int64_t r = 0; r < nrows; r++) mrow[r] = mstar[r] * f;
        try_shift(Rt);
    }
    return nchanged;
}

void init_once() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        // the CPU decoders read the fp16 table that ggml_init fills
        struct ggml_init_params params = { 1024, nullptr, true };
        ggml_free(ggml_init(params));
    });
}

} // namespace

bool ggml_quantize_mean_rule_supported(enum ggml_type type) {
    return get_dequant(type) != nullptr;
}

int64_t ggml_quantize_mean_rule(enum ggml_type type, const float * src, void * vdst, int64_t nrows, int64_t n_per_row,
        const float * imatrix, const float * mean) {
    const deq_fn deq = get_dequant(type);
    if (!deq || !src || !vdst || !imatrix || !mean || nrows <= 0 || n_per_row % QK_K != 0) return -1;
    init_once();
    const int64_t k = n_per_row;
    uint8_t * dst = (uint8_t *) vdst;
    std::vector<double> var(k), mu(k);
    for (int64_t j = 0; j < k; j++) {
        mu[j] = (double) mean[j];
        var[j] = std::max((double) imatrix[j] - mu[j] * mu[j], 0.0);
    }
    if (type == GGML_TYPE_IQ2_KT) {
        return rule_iq2_kt(src, dst, nrows, k, imatrix, var.data(), mu.data());
    }
    const size_t rb = ggml_row_size(type, k);
    PWLayout PL;
    const bool perweight = make_layout(type, PL);
    Scratch S;
    S2 G;
    SZ Z;
    std::vector<double> x(k);
    std::vector<float> ylib(k), ypred(k), ytmp(k);
    std::vector<uint8_t> zero(k), neg0(k), negz(k), saved(rb);
    int64_t changes = 0;   // rows whose bytes changed
    for (int64_t r = 0; r < nrows; r++) {
        uint8_t * row = dst + r * rb;
        const float * xr = src + r * k;
        std::memcpy(saved.data(), row, rb);
        for (int64_t j = 0; j < k; j++) x[j] = (double) xr[j];
        deq(row, ylib.data(), k);
        bool parse_ok = true;
        if (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_KT) {
            for (int64_t j = 0; j < k; j++) zero[j] = xr[j] == 0.0f;
        }
        if (type == GGML_TYPE_IQ2_S) {
            iq2s_parse(row, k, G);
            iq2s_values(G, k, ypred.data());
            for (int64_t j = 0; j < k && parse_ok; j++) parse_ok = ypred[j] == ylib[j];
            if (parse_ok) {
                // the zeros' sign bits are cleared first (y_pos), the quantizer's signs kept in neg0
                std::memcpy(ytmp.data(), ylib.data(), k * sizeof(float));
                for (int64_t j = 0; j < k; j++) {
                    neg0[j] = zero[j] && ((G.neg[j / 8] >> (j % 8)) & 1);
                    if (neg0[j]) { G.neg[j / 8] &= (uint8_t) ~(1 << (j % 8)); ytmp[j] = -ytmp[j]; }
                }
                steer_row(ytmp.data(), zero.data(), neg0.data(), x.data(), mu.data(), k, negz.data(), Z);
                for (int64_t j = 0; j < k; j++) if (negz[j]) G.neg[j / 8] |= (uint8_t) (1 << (j % 8));
                rule_iq2s_row(G, k, x.data(), var.data(), mu.data(), S);
                iq2s_write(row, k, G);
                iq2s_values(G, k, ypred.data());
            }
        } else if (type == GGML_TYPE_IQ3_KT) {
            // block_iq3_kt: scales[4] | ql[64] | qh[32]; the sign of weight 32 b + j is bit b of qh[j]
            auto qh_of = [row](int64_t j) { return row + 4 + (j / 256) * 100 + 68 + (j % 32); };
            for (int64_t j = 0; j < k; j++) {
                neg0[j] = zero[j] && ((*qh_of(j) >> ((j % 256) / 32)) & 1);
                if (zero[j]) *qh_of(j) = (uint8_t) (*qh_of(j) & ~(1 << ((j % 256) / 32)));
            }
            deq(row, ytmp.data(), k);
            steer_row(ytmp.data(), zero.data(), neg0.data(), x.data(), mu.data(), k, negz.data(), Z);
            for (int64_t j = 0; j < k; j++) {
                if (zero[j] && negz[j]) *qh_of(j) = (uint8_t) (*qh_of(j) | (1 << ((j % 256) / 32)));
                ypred[j] = (zero[j] && negz[j]) ? -ytmp[j] : ytmp[j];
            }
        } else if (type == GGML_TYPE_IQ2_KL) {
            rule_kl_row(row, k, x.data(), var.data(), mu.data(), S, ypred.data(), ylib.data(), &parse_ok);
        } else if (perweight) {
            rule_perweight_row(PL, type, row, k, x.data(), var.data(), mu.data(), S, ypred.data(), ylib.data(), &parse_ok);
        }
        bool ok = parse_ok;
        if (ok) {
            // the row must decode to exactly what the rule predicted, else it keeps the quantizer's bytes
            deq(row, ytmp.data(), k);
            for (int64_t j = 0; j < k && ok; j++) ok = ytmp[j] == ypred[j];
        }
        if (!ok) {
            std::memcpy(row, saved.data(), rb);
            continue;
        }
        changes += std::memcmp(row, saved.data(), rb) != 0;
    }
    return changes;
}
