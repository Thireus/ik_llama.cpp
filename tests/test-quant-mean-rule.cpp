// Checks the mean-input rule (ggml_quantize_mean_rule) on a synthetic matrix whose inputs have a non-zero mean.
//
// The expected squared output error of a row is sum_j var_j d_j^2 + (d . mu)^2, with d the quantization error and
// mu, var the mean and variance of the inputs. For every type that has the rule:
//   - the error goes down and the plain squared error (NMSE) does not go up by more than 5 %
//   - with a zero mean the rule changes nothing
// and a type without the rule returns -1 and leaves the data as it is.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

constexpr int64_t kRows = 32;
constexpr int64_t kPerRow = 1024;

struct Inputs {
    std::vector<float> x, imatrix, mean, zero_mean;
    std::vector<double> var, mu;
};

static void make_inputs(Inputs & in) {
    std::mt19937 rng(4321);
    std::normal_distribution<float> w(0.0f, 0.02f);
    std::normal_distribution<double> m(0.2, 0.5);
    std::uniform_real_distribution<double> s(0.3, 1.2), u(0.0, 1.0);
    in.x.resize(kRows*kPerRow);
    for (auto & v : in.x) {
        const double r = u(rng);
        v = r < 0.055 ? -0.0f : r < 0.11 ? 0.0f : w(rng);  // exact zeros, as in an FP4 checkpoint
    }
    in.imatrix.resize(kPerRow); in.mean.resize(kPerRow); in.zero_mean.assign(kPerRow, 0.0f);
    in.var.resize(kPerRow); in.mu.resize(kPerRow);
    for (int64_t j = 0; j < kPerRow; ++j) {
        const double mu = m(rng), sd = s(rng);
        in.mean[j] = (float) mu;
        in.imatrix[j] = (float) (mu*mu + sd*sd);
        in.mu[j] = in.mean[j];
        in.var[j] = std::max((double) in.imatrix[j] - in.mu[j]*in.mu[j], 0.0);
    }
}

static void errors(ggml_type type, const Inputs & in, const std::vector<uint8_t> & q, double & eoe, double & nmse) {
    const ggml_type_traits_t tr = ggml_internal_get_type_traits(type);
    const size_t row_size = ggml_row_size(type, kPerRow);
    std::vector<float> y(kPerRow);
    double num = 0, den = 0, d2 = 0, x2 = 0;
    for (int64_t row = 0; row < kRows; ++row) {
        tr.to_float(q.data() + row*row_size, y.data(), kPerRow);
        const float * x = in.x.data() + row*kPerRow;
        double vd = 0, md = 0, vx = 0, mx = 0;
        for (int64_t j = 0; j < kPerRow; ++j) {
            const double d = (double) y[j] - x[j];
            vd += in.var[j]*d*d; md += in.mu[j]*d;
            vx += in.var[j]*x[j]*x[j]; mx += in.mu[j]*x[j];
            d2 += d*d; x2 += (double) x[j]*x[j];
        }
        num += vd + md*md;
        den += vx + mx*mx;
    }
    eoe = num/den;
    nmse = d2/x2;
}

static bool test_type(ggml_type type) {
    Inputs in;
    make_inputs(in);
    const char * name = ggml_type_name(type);
    const size_t row_size = ggml_row_size(type, kPerRow);
    std::vector<uint8_t> plain(kRows*row_size);
    ggml_quantize_chunk(type, in.x.data(), plain.data(), 0, kRows, kPerRow, in.imatrix.data(), nullptr);

    std::vector<uint8_t> q = plain;
    const int64_t n0 = ggml_quantize_mean_rule(type, in.x.data(), q.data(), kRows, kPerRow, in.imatrix.data(), in.zero_mean.data());
    if (n0 != 0 || q != plain) {
        printf("%s: with a zero mean the rule changed %d rows\n", name, (int) n0);
        return false;
    }
    const int64_t n = ggml_quantize_mean_rule(type, in.x.data(), q.data(), kRows, kPerRow, in.imatrix.data(), in.mean.data());
    double e0, e1, s0, s1;
    errors(type, in, plain, e0, s0);
    errors(type, in, q, e1, s1);
    if (n <= 0 || !(e1 < e0) || s1 > 1.05*s0) {
        printf("%s: %d rows changed, error %.5f -> %.5f, NMSE %.5f -> %.5f\n", name, (int) n, e0, e1, s0, s1);
        return false;
    }
    printf("%s: OK (%d of %d rows changed, error %.5f -> %.5f (-%.1f %%), NMSE %.5f -> %.5f)\n", name, (int) n, (int) kRows,
            e0, e1, 100.0*(1.0 - e1/e0), s0, s1);
    return true;
}

static bool test_unsupported(ggml_type type) {
    Inputs in;
    make_inputs(in);
    const size_t row_size = ggml_row_size(type, kPerRow);
    std::vector<uint8_t> plain(kRows*row_size);
    ggml_quantize_chunk(type, in.x.data(), plain.data(), 0, kRows, kPerRow, in.imatrix.data(), nullptr);
    std::vector<uint8_t> q = plain;
    const int64_t n = ggml_quantize_mean_rule(type, in.x.data(), q.data(), kRows, kPerRow, in.imatrix.data(), in.mean.data());
    if (n != -1 || q != plain || ggml_quantize_mean_rule_supported(type)) {
        printf("%s: a type without the rule returned %d\n", ggml_type_name(type), (int) n);
        return false;
    }
    printf("%s: OK (no rule, data unchanged)\n", ggml_type_name(type));
    return true;
}

int main() {
    struct ggml_init_params params = {
        /* .mem_size   = */ 1*1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(params);

    const ggml_type types[] = {
        GGML_TYPE_IQ2_K, GGML_TYPE_IQ2_KS, GGML_TYPE_IQ2_KL, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_KT,
        GGML_TYPE_IQ3_KS, GGML_TYPE_IQ3_KT, GGML_TYPE_IQ4_KS,
    };
    int n_failed = 0;
    for (auto type : types) {
        if (!ggml_quantize_mean_rule_supported(type) || !test_type(type)) {
            ++n_failed;
        }
    }
    if (!test_unsupported(GGML_TYPE_Q4_K)) {
        ++n_failed;
    }

    ggml_quantize_free();
    ggml_free(ctx);

    if (n_failed > 0) {
        printf("%d checks failed\n", n_failed);
        return 1;
    }
    printf("all %d types OK\n", (int) (sizeof(types)/sizeof(types[0])));
    return 0;
}
