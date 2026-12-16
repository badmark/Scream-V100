# toolchain.sh: sourced by build.sh, engine-q4e/build.sh, engine-inkling2/build.sh and setup.sh (which define say and die).
# pick_toolchain sets NVCC, CUDA_VER and HOSTCXX from the environment (CUDA=<toolkit root>, HOSTCXX=<compiler>) and stops
# with a plain message when the toolkit is not CUDA 12.x (CUDA 13 dropped Maxwell sm_50/52 and Pascal sm_60/61) or the
# host compiler is newer than that toolkit accepts.
# resolve_mp_archs resolves ARCH (auto|all|m|p|50|52|60|61|comma/semicolon list) into ARCH_LIST (CMake list) and NVCC_GENCODE (nvcc flags).
pick_toolchain() {
  if [ -n "${CUDA:-}" ]; then
    NVCC=$CUDA/bin/nvcc
    export PATH=$CUDA/bin:$PATH
  else
    NVCC=$(command -v nvcc || true)
  fi
  [ -n "$NVCC" ] && [ -x "$NVCC" ] || die "no nvcc (install CUDA 12.x, or set CUDA=<toolkit root>)"
  CUDA_VER=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
  case "$CUDA_VER" in
    12.*) ;;
    *) die "CUDA $CUDA_VER: a 12.x toolkit is needed (CUDA 13 dropped Maxwell sm_50/52 and Pascal sm_60/61); ours is 12.4.131" ;;
  esac
  if [ -z "${HOSTCXX:-}" ]; then
    HOSTCXX=$(command -v g++-13 || command -v g++ || true)
  fi
  [ -n "$HOSTCXX" ] && [ -x "$(command -v "$HOSTCXX")" ] || die "no host C++ compiler (install g++-13, or set HOSTCXX)"
  HOSTCXX=$(command -v "$HOSTCXX")
  # nvcc refuses a newer gcc than its release supports: 12.0-12.3 up to gcc 12, 12.4-12.7 up to 13, 12.8 and later up to 14
  local gcc_major cuda_minor gcc_max id
  gcc_major=$("$HOSTCXX" -dumpversion | cut -d. -f1)
  cuda_minor=${CUDA_VER#12.}
  gcc_max=12
  [ "$cuda_minor" -ge 4 ] && gcc_max=13
  [ "$cuda_minor" -ge 8 ] && gcc_max=14
  id=$("$HOSTCXX" --version 2>/dev/null || true)
  if [[ "$id" != *clang* ]] && [ "$gcc_major" -gt "$gcc_max" ]; then
    die "$HOSTCXX is gcc $gcc_major, CUDA $CUDA_VER takes gcc $gcc_max at most: install g++-$gcc_max and set HOSTCXX=g++-$gcc_max"
  fi
  command -v cmake >/dev/null || die "no cmake (3.22 or newer)"
  command -v git >/dev/null || die "no git"
}

resolve_mp_archs() {
  local spec="${1:-auto}"
  local raw=""
  case "$spec" in
    ""|auto)
      if command -v nvidia-smi >/dev/null 2>&1; then
        raw=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
          | awk -F. '/^[56]\.[012]$/ {print $1 $2}' | sort -u | paste -sd';' - || true)
      fi
      [ -n "$raw" ] || raw="52;60;61"
      ;;
    all|mp|m+p) raw="50;52;60;61" ;;
    m|maxwell)  raw="50;52" ;;
    p|pascal)   raw="60;61" ;;
    *)
      raw=$(echo "$spec" | tr ', ' ';;' | sed 's/sm_//g; s/compute_//g; s/;;*/;/g; s/^;//; s/;$//')
      ;;
  esac
  local IFS=';'
  local a
  local out=()
  NVCC_GENCODE=()
  for a in $raw; do
    case "$a" in
      50|52|60|61)
        out+=("$a")
        NVCC_GENCODE+=(-gencode "arch=compute_${a},code=sm_${a}")
        ;;
      *)
        die "unsupported ARCH '$a' (M-series Maxwell: 50, 52; P-series Pascal: 60, 61; or auto, all, m, p)"
        ;;
    esac
  done
  [ "${#out[@]}" -gt 0 ] || die "no valid CUDA architectures in ARCH='$spec'"
  ARCH_LIST=$(IFS=';'; echo "${out[*]}")
}
