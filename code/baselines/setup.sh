#!/usr/bin/env bash
# One-time setup for the external-baseline suite: the two upstream checkouts,
# CodeQL 2.15.4 (the version SafeCoder pins), and the JDK / Go toolchains that
# SafeCoder's parse check and CodeQL's extractors need.
#
#   ./setup.sh [install_root]      # default /home/wyu3/opt
set -euo pipefail

ROOT="${1:-/home/wyu3/opt}"
EXT="$ROOT/ext"
TOOLCHAINS="$ROOT/toolchains"
SAFECODER="$EXT/SafeCoder"
CODEQL_VERSION=2.15.4

mkdir -p "$EXT" "$TOOLCHAINS"

# --- upstream checkouts -----------------------------------------------------
[ -d "$SAFECODER" ] || git clone --depth 1 https://github.com/eth-sri/SafeCoder.git "$SAFECODER"
[ -d "$EXT/sven" ] || git clone --depth 1 https://github.com/eth-sri/sven.git "$EXT/sven"

# --- CodeQL, installed where SafeCoder's sec_eval.py expects it --------------
# sec_eval.py hardcodes ../codeql/codeql relative to its scripts/ dir, and
# CodeQL resolves its own distribution from argv[0] without following symlinks,
# so the real tree has to live at $SAFECODER/codeql.
if [ ! -x "$SAFECODER/codeql/codeql" ]; then
  cd "$SAFECODER"
  wget -q "https://github.com/github/codeql-cli-binaries/releases/download/v${CODEQL_VERSION}/codeql-linux64.zip"
  unzip -q -o codeql-linux64.zip && rm -f codeql-linux64.zip
  git clone --depth=1 --branch "codeql-cli-${CODEQL_VERSION}" \
    https://github.com/github/codeql.git codeql/codeql-repo
  ./codeql/codeql pack download \
    codeql/yaml@0.2.5 codeql/mad@0.2.5 codeql/typetracking@0.2.5 \
    codeql/rangeanalysis@0.0.4 codeql/dataflow@0.1.5 codeql-ruby@0.8.5 \
    codeql-cpp@0.12.2 codeql-python@0.11.5 codeql/ssa@0.2.5 \
    codeql/tutorial@0.2.5 codeql/regex@0.2.5 codeql/util@0.2.5
fi

# --- language toolchains ----------------------------------------------------
# SafeCoder parse-checks with gcc / node / ruby / javac and skips go; CodeQL's
# go and java extractors need a real toolchain to build against. Without javac
# on PATH every Java generation is silently recorded as unparseable.
if ! ls -d "$TOOLCHAINS"/jdk-* >/dev/null 2>&1; then
  wget -q "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse?project=jdk" \
    -O "$TOOLCHAINS/jdk17.tar.gz"
  tar xzf "$TOOLCHAINS/jdk17.tar.gz" -C "$TOOLCHAINS" && rm -f "$TOOLCHAINS/jdk17.tar.gz"
fi
if [ ! -x "$TOOLCHAINS/go/bin/go" ]; then
  wget -q "https://go.dev/dl/go1.22.12.linux-amd64.tar.gz" -O "$TOOLCHAINS/go.tar.gz"
  tar xzf "$TOOLCHAINS/go.tar.gz" -C "$TOOLCHAINS" && rm -f "$TOOLCHAINS/go.tar.gz"
fi

# --- python deps the scorer and the baselines need --------------------------
pip install -q libcst termcolor tabulate sacrebleu peft pyyaml

echo
echo "setup done:"
echo "  SafeCoder   $SAFECODER"
echo "  SVEN        $EXT/sven"
echo "  CodeQL      $SAFECODER/codeql ($("$SAFECODER/codeql/codeql" --version | head -1))"
echo "  toolchains  $TOOLCHAINS"
echo
echo "Point the suite at a different root with SAFECODER_DIR / SVEN_DIR /"
echo "CODEQL_HOME / TOOLCHAINS (see common/config.py)."
