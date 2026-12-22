#!/usr/bin/env python3
# Run between the CMake configure step (Ninja generators) and "cmake --build" in the CUDA release builds.
#
# cicc from CUDA 12.8 needs about 14 GB to compile one fattn-mma-f16 instance file with 64 columns
# (ncols1 * ncols2) and about 4.4 GB for one with 32 columns when it targets sm_120; CUDA 12.9 and
# later need about 1 GB. The hosted runners have 16 GB, and the f16, q8 and q4 files of one case come
# one after the other in the build order, so two or three of them compile at once and the build runs
# out of memory. This puts the 64-column files in one Ninja pool of depth 1 and the 32-column files in
# another: at most one of each compiles at a time while the rest of the build goes on beside them.
#
# usage: fattn-ninja-pool.py BUILD_DIR

import glob
import os
import re
import sys

POOLS = [(64, "fattn_mma_64"), (32, "fattn_mma_32")]  # (columns from, pool), largest first
BUILD_OUTPUTS = re.compile(r"build ((?:\$.|[^:$\r\n])*):")
INSTANCE = re.compile(r"fattn-mma-f16-instance-ncols1_(\d+)-ncols2_(\d+)(?:_q\d+)?\.cu\.o(?:bj)?$")


def cuda_version(build_dir):
    for path in glob.glob(os.path.join(build_dir, "CMakeFiles", "*", "CMakeCUDACompiler.cmake")):
        with open(path, encoding="utf-8") as f:
            m = re.search(r'set\(CMAKE_CUDA_COMPILER_VERSION "(\d+)\.(\d+)', f.read())
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def pool_for(line):
    m = BUILD_OUTPUTS.match(line)
    inst = m and INSTANCE.search(m.group(1).strip())
    if not inst:
        return None
    columns = int(inst.group(1)) * int(inst.group(2))
    return next((pool for first, pool in POOLS if columns >= first), None)


def eol_of(line):
    return line[len(line.rstrip("\r\n")):] or "\n"


def add_pools(path, counts):
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.readlines()
    out = []
    changed = False
    for i, line in enumerate(lines):
        out.append(line)
        pool = pool_for(line)
        if not pool:
            continue
        counts[pool] = counts.get(pool, 0) + 1
        if i + 1 < len(lines) and lines[i + 1].strip().startswith("pool = "):
            continue
        out.append(f"  pool = {pool}{eol_of(line)}")
        changed = True
    if changed:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.writelines(out)


def main(build_dir):
    version = cuda_version(build_dir)
    if version is None or version >= (12, 9):
        print(f"fattn-ninja-pool: CUDA {'%d.%d' % version if version else 'not found'}: nothing to do")
        return 0
    rules = os.path.join(build_dir, "CMakeFiles", "rules.ninja")
    if not os.path.exists(rules):
        print(f"::warning::fattn-ninja-pool: {rules} not found: not a Ninja build, nothing changed")
        return 0
    counts = {}
    for path in glob.glob(os.path.join(build_dir, "*.ninja")) + glob.glob(os.path.join(build_dir, "CMakeFiles", "*.ninja")):
        add_pools(path, counts)
    if not counts:
        print("::warning::fattn-ninja-pool: no fattn-mma instance of 32 or more columns found in the build files")
        return 0
    # rules.ninja is included once by every build file, before its build statements
    with open(rules, encoding="utf-8", newline="") as f:
        text = f.read()
    eol = "\r\n" if "\r\n" in text else "\n"
    with open(rules, "a", encoding="utf-8", newline="") as f:
        for pool in sorted(counts):
            if f"pool {pool}{eol}" not in text:
                f.write(f"{eol}pool {pool}{eol}  depth = 1{eol}")
    done = ", ".join(f"{counts[pool]} in {pool}" for pool in sorted(counts))
    print(f"fattn-ninja-pool: CUDA {version[0]}.{version[1]}: compile steps {done} (depth 1 each)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
