#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${CUTLASS_ROOT:?Set CUTLASS_ROOT to your existing CUTLASS 4.4.2 tree}"
project=$(pwd -P)
cutlass=$(cd -- "$CUTLASS_ROOT" && pwd -P)
[[ -f "$cutlass/include/cutlass/cutlass.h" ]] || { echo 'CUTLASS headers are missing' >&2; exit 1; }
nvcc=$(realpath -- "$(command -v -- "${NVCC:-nvcc}")")
cxx=$(realpath -- "$(command -v -- "${CXX:-c++}")")
runtime_lib="$(dirname -- "$nvcc")/../lib64"
[[ -f "$runtime_lib/libcudart_static.a" ]] || { echo 'CUDA static runtime is missing' >&2; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
# CUDA device assertions can keep header names even when host prefix mapping is enabled.
# Compile from relative copies so callers' source and dependency paths stay out of the binaries.
mkdir -p "$stage/cutlass/tools/util"
cp -R -- src "$stage/src"
cp -R -- "$cutlass/include" "$stage/cutlass/include"
cp -R -- "$cutlass/tools/util/include" "$stage/cutlass/tools/util/include"
cd -- "$stage"
flags=(-std=c++17 -O3 --cudart=static --cudadevrt=none --compress-mode=none --keep --keep-dir .
       -gencode arch=compute_120a,code=sm_120a -Isrc
       -Xcompiler "-ffile-prefix-map=$stage=.")
# Each CUDA executable is a single translation unit with its own device image.
# Link its host object directly to avoid a second, empty device-link image that
# records the build machine's CUDA library search path in a compiler note.
cxx_link=()
[[ "${PEARL_STATIC_CXX:-0}" == "1" ]] && cxx_link=(-static-libstdc++ -static-libgcc)
compile_cuda() {
    local input=$1 output=$2
    shift 2
    "$nvcc" "${flags[@]}" --frandom-seed="$output" \
        "-Xcudafe=--orig_src_path_name=fp8miner/$input" "-Xcicc=--orig_src_path_name=fp8miner/$input" \
        "$@" -c "$input" -o "$output.o"
    "$cxx" "$output.o" "$runtime_lib/libcudart_static.a" "${cxx_link[@]}" -lcrypto -ldl -lrt -pthread -o "$output"
}
compile_cuda src/scan.cu pearl-fp8-scan --expt-relaxed-constexpr -DPEARL_WITH_CUTLASS \
    -Icutlass/include -Icutlass/tools/util/include
if [[ "${PEARL_PATCH_SASS:-1}" == "1" && -f "$project/patch_sass.py" ]]; then
    python3 -B "$project/patch_sass.py" pearl-fp8-scan pearl-fp8-scan-reuse pearl-fp8-scan-turbo
    mv pearl-fp8-scan-reuse pearl-fp8-scan
    rm -f pearl-fp8-scan-turbo
    if command -v cuobjdump >/dev/null 2>&1; then
        bad=$(cuobjdump -sass pearl-fp8-scan 2>&1 | grep -cE 'ERROR|INVALID|\?\?\?' || true)
        [[ "$bad" == "0" ]] || { echo "SASS verification failed: bad=$bad" >&2; exit 1; }
    fi
fi
compile_cuda src/gpu_proof.cu pearl-fp8-open
"$cxx" -std=c++17 -O3 -fPIC -shared -fopenmp -ffp-contract=off \
    "-ffile-prefix-map=$stage=." src/fast_prepare.cpp -o fast_prepare.native.so
strip --strip-all --remove-section=.comment -- pearl-fp8-scan pearl-fp8-open fast_prepare.native.so
mkdir -p "$project/build"
install -m 755 -- pearl-fp8-scan pearl-fp8-open fast_prepare.native.so "$project/build/"
