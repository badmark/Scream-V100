#!/usr/bin/env bash
# engine-q4e/build.sh: q4e, our own engine for Qwen4-35B-A3B on two NVIDIA M-series (sm_50, sm_52) or P-series
# (sm_60, sm_61) GPUs. One CUDA file (src/q4e.cu with its headers) and two plain C++ files; no CMake, no third-party code.
#
#   bash engine-q4e/build.sh                          # auto-detect installed M/P GPUs (else sm_52;60;61)
#   ARCH=52 bash engine-q4e/build.sh                  # Tesla M40 / M60 / M4 / M6 (Maxwell sm_52)
#   ARCH=60 bash engine-q4e/build.sh                  # Tesla P100 (Pascal sm_60)
#   ARCH=61 bash engine-q4e/build.sh                  # Tesla P40 / P4 / P6 / Titan Xp / GTX 10x0 (Pascal sm_61)
#   ARCH=all bash engine-q4e/build.sh                 # fatbinary for all M and P series GPUs (sm_50;52;60;61)
#   CUDA=/usr/local/cuda-12.4 bash engine-q4e/build.sh
#   BENCH=1 bash engine-q4e/build.sh                  # also the chunked-read bench (build/pf_bench)
#
# Output: engine-q4e/build/q4e. src/q4e.cu is one large translation unit (every window size has its own kernels and graphs):
# it compiles in 6-10 minutes on one core and takes ~3 GB of RAM. Never build beside a loaded engine on a machine that is short
# of RAM.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
say() { echo "q4e build: $*"; }
die() { echo "q4e build: $*" >&2; exit 1; }
. "$ROOT/scripts/toolchain.sh"
pick_toolchain
resolve_mp_archs "${ARCH:-auto}"
say "nvcc $CUDA_VER ($NVCC), host compiler $("$HOSTCXX" -dumpfullversion 2>/dev/null || echo '?') ($HOSTCXX), archs $ARCH_LIST"

B=$HERE/build
mkdir -p "$B"
# Q4E_TITAN enables runtime-selected FP32 prompt GEMM on M-series (sm_50/52) & P40/P4/P6/Titan Xp (sm_61),
# native FP16 prompt GEMM on P100 (sm_60), and automatic Q6_K->Q5_K down-expert sizing on <= 12 GB cards.
NV=("$NVCC" -O3 -std=c++17 "${NVCC_GENCODE[@]}" -ccbin "$HOSTCXX" -diag-suppress 177 -Wno-deprecated-gpu-targets -DQ4E_TITAN ${Q4E_NVFLAGS:-})
# the host files beside the long CUDA compile
"${NV[@]}" -c -o "$B/gguf_min.o" "$HERE/src/gguf_min.cpp" &
P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$HERE/src/q4e_serve.cpp" &
P2=$!
say "compiling src/q4e.cu (6-10 minutes)"
nice -n 5 "${NV[@]}" -c -o "$B/q4e.o" "$HERE/src/q4e.cu"
wait "$P1" || die "src/gguf_min.cpp did not compile"
wait "$P2" || die "src/q4e_serve.cpp did not compile"
"${NV[@]}" -o "$B/q4e" "$B/q4e.o" "$B/gguf_min.o" "$B/q4e_serve.o"
say "done: $B/q4e"

if [ "${BENCH:-0}" = 1 ]; then
  say "compiling bench/pf_bench.cu (the chunked read against the windows; MAXPOS 40960 for its 36k read)"
  nice -n 5 "${NV[@]}" -DQ4E_MAXPOS=40960 -o "$B/pf_bench" "$HERE/bench/pf_bench.cu" "$B/gguf_min.o" "$B/q4e_serve.o"
  say "done: $B/pf_bench"
fi
