#!/usr/bin/env python3
# Run between the CMake configure step (Ninja generators) and "cmake --build" in the CUDA release builds.
#
# cicc from CUDA 12.8 needs about 14 GB to compile one fattn-mma-f16 instance file with 64 columns
# (ncols1 * ncols2) when it targets sm_120; CUDA 12.9 and later need about 1 GB. The hosted runners
# have 16 GB, and the f16, q8 and q4 files of one case come one after the other in the build order,
# so two or three of them compile at once and the build runs out of memory. This puts those files in
# a Ninja pool of depth 1: they compile one at a time while the rest of the build goes on beside them.
#
# usage: fattn-ninja-pool.py BUILD_DIR

import glob
import os
import re
import sys

POOL = "fattn_mma_64"
MIN_COLUMNS = 64
BUILD_OUTPUTS = re.compile(r"build ((?:\$.|[^:$\r\n])*):")
INSTANCE = re.compile(r"fattn-mma-f16-instance-ncols1_(\d+)-ncols2_(\d+)(?:_q\d+)?\.cu\.o(?:bj)?$")


def cuda_version(build_dir):
    for path in glob.glob(os.path.join(build_dir, "CMakeFiles", "*", "CMakeCUDACompiler.cmake")):
        with open(path, encoding="utf-8") as f:
            m = re.search(r'set\(CMAKE_CUDA_COMPILER_VERSION "(\d+)\.(\d+)', f.read())
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def eol_of(line):
    return line[len(line.rstrip("\r\n")):] or "\n"


def add_pool(path):
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.readlines()
    out = []
    added = pooled = 0
    for i, line in enumerate(lines):
        out.append(line)
        m = BUILD_OUTPUTS.match(line)
        if not m:
            continue
        inst = INSTANCE.search(m.group(1).strip())
        if not inst or int(inst.group(1)) * int(inst.group(2)) < MIN_COLUMNS:
            continue
        if i + 1 < len(lines) and lines[i + 1].strip() == f"pool = {POOL}":
            pooled += 1
            continue
        out.append(f"  pool = {POOL}{eol_of(line)}")
        added += 1
    if added:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.writelines(out)
    return added + pooled


def main(build_dir):
    version = cuda_version(build_dir)
    if version is None or version >= (12, 9):
        print(f"fattn-ninja-pool: CUDA {'%d.%d' % version if version else 'not found'}: nothing to do")
        return 0
    rules = os.path.join(build_dir, "CMakeFiles", "rules.ninja")
    if not os.path.exists(rules):
        print(f"::warning::fattn-ninja-pool: {rules} not found: not a Ninja build, nothing changed")
        return 0
    pooled = 0
    for path in glob.glob(os.path.join(build_dir, "*.ninja")) + glob.glob(os.path.join(build_dir, "CMakeFiles", "*.ninja")):
        pooled += add_pool(path)
    if not pooled:
        print("::warning::fattn-ninja-pool: no 64-column fattn-mma instance found in the build files")
        return 0
    # rules.ninja is included once by every build file, before its build statements
    with open(rules, encoding="utf-8", newline="") as f:
        text = f.read()
    if f"pool {POOL}" not in text:
        eol = "\r\n" if "\r\n" in text else "\n"
        with open(rules, "a", encoding="utf-8", newline="") as f:
            f.write(f"{eol}pool {POOL}{eol}  depth = 1{eol}")
    print(f"fattn-ninja-pool: CUDA {version[0]}.{version[1]}: {pooled} compile steps in pool {POOL} (depth 1)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
