#!/usr/bin/env bash
# install_mopsa.sh – install mopsa-analyzer from source
#
# Installs LLVM/Clang 14 system dependencies, clones mopsa-analyzer, builds it
# with the current opam switch, and exposes `mopsa` and `mopsa-c` on PATH via
# /usr/local/bin wrappers.
#
# Usage:
#   ./install_mopsa.sh [--repo <git-url>] [--ref <branch-or-tag>] [--dir <install-dir>]
#
# Defaults:
#   --repo  https://gitlab.com/mopsa/mopsa-analyzer.git
#   --ref   main
#   --dir   /opt/mopsa

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MOPSA_REPO="https://gitlab.com/mopsa/mopsa-analyzer.git"
MOPSA_REF="main"
MOPSA_DIR="/opt/mopsa"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) MOPSA_REPO="$2"; shift 2 ;;
    --ref)  MOPSA_REF="$2";  shift 2 ;;
    --dir)  MOPSA_DIR="$2";  shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

CURRENT_USER="$(id -un)"

echo "=== install_mopsa.sh ==="
echo "Repo : $MOPSA_REPO"
echo "Ref  : $MOPSA_REF"
echo "Dir  : $MOPSA_DIR"
echo ""

# ---------------------------------------------------------------------------
# 1. System dependencies (requires sudo)
# ---------------------------------------------------------------------------
echo "[1/5] Installing system dependencies..."
sudo apt-get install -y --no-install-recommends curl gnupg lsb-release ca-certificates -qq

# Add the official LLVM apt repository for LLVM 18 (skip if already present and valid)
DISTRO_CODENAME="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-${VERSION_CODENAME:-noble}}")"
if ! curl -fsSL --head "https://apt.llvm.org/${DISTRO_CODENAME}/dists/llvm-toolchain-${DISTRO_CODENAME}-18/Release" &>/dev/null; then
  echo "  apt.llvm.org has no entry for '$DISTRO_CODENAME', falling back to 'noble'..."
  DISTRO_CODENAME="noble"
fi
if [[ ! -f /etc/apt/sources.list.d/llvm-18.list ]] || \
   ! grep -q "llvm-toolchain-${DISTRO_CODENAME}-18" /etc/apt/sources.list.d/llvm-18.list 2>/dev/null; then
  echo "  Adding LLVM 18 apt repository (distro: $DISTRO_CODENAME)..."
  curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
    | sudo gpg --yes --dearmor -o /usr/share/keyrings/llvm-snapshot.gpg
  echo "deb [signed-by=/usr/share/keyrings/llvm-snapshot.gpg] https://apt.llvm.org/${DISTRO_CODENAME}/ llvm-toolchain-${DISTRO_CODENAME}-18 main" \
    | sudo tee /etc/apt/sources.list.d/llvm-18.list > /dev/null
  sudo apt-get update -qq
else
  echo "  LLVM 18 apt repository already configured, skipping."
fi

sudo apt-get install -y --no-install-recommends \
  llvm-18 \
  clang-18 \
  llvm-18-dev \
  libclang-18-dev \
  libclang-cpp18-dev \
  libgmp-dev \
  libmpfr-dev \
  pkg-config \
  autoconf \
  make \
  rsync \
  git

# Add the libclang-cpp symlink expected by Mopsa's configure script
SYMLINK="/usr/lib/x86_64-linux-gnu/libclang-cpp.so"
if [[ ! -e "$SYMLINK" && ! -L "$SYMLINK" ]]; then
  echo "  Creating $SYMLINK"
  sudo ln -sf /usr/lib/llvm-18/lib/libclang-cpp.so.18 "$SYMLINK"
else
  echo "  $SYMLINK already exists, skipping."
fi

# ---------------------------------------------------------------------------
# 2. Clone (or update) the repository
# ---------------------------------------------------------------------------
echo ""
echo "[2/5] Cloning mopsa-analyzer ($MOPSA_REF) into $MOPSA_DIR..."
if [[ -d "$MOPSA_DIR/.git" ]]; then
  REMOTE_COMMIT="$(git ls-remote "$MOPSA_REPO" "$MOPSA_REF" | awk '{print $1}')"
  LOCAL_COMMIT="$(git -C "$MOPSA_DIR" rev-parse HEAD 2>/dev/null || true)"
  if [[ -n "$REMOTE_COMMIT" && "$LOCAL_COMMIT" == "$REMOTE_COMMIT" ]]; then
    echo "  Already up-to-date at $LOCAL_COMMIT, skipping."
  else
    echo "  Existing checkout found – pulling latest from $MOPSA_REF..."
    sudo git -C "$MOPSA_DIR" fetch --depth 1 origin "$MOPSA_REF"
    sudo git -C "$MOPSA_DIR" checkout FETCH_HEAD
  fi
else
  sudo rm -rf "$MOPSA_DIR"
  sudo git clone --depth 1 --branch "$MOPSA_REF" "$MOPSA_REPO" "$MOPSA_DIR"
fi
sudo chown -R "$CURRENT_USER:$CURRENT_USER" "$MOPSA_DIR"

# ---------------------------------------------------------------------------
# 2b. Install opam (OCaml package manager) if not present
# ---------------------------------------------------------------------------
if ! command -v opam &>/dev/null; then
  echo ""
  echo "[2b] Installing opam..."
  sudo apt-get install -y --no-install-recommends opam 2>/dev/null || true
  if ! command -v opam &>/dev/null; then
    curl -fsSL https://raw.githubusercontent.com/ocaml/opam/master/shell/install.sh \
      | sudo bash -s -- --version 2.2.1
  fi
else
  echo "[2b] opam already installed ($(opam --version)), skipping."
fi

# Initialise opam root if not yet done
if [[ ! -d "$HOME/.opam" ]]; then
  echo "  Initialising opam (this installs OCaml, takes a few minutes)..."
  opam init --disable-sandboxing --auto-setup -y
fi
eval "$(opam env)"

# Create the 4.14.2 switch only if it doesn't exist yet
if ! opam switch list --short 2>/dev/null | grep -qx "4.14.2"; then
  echo "  Creating opam switch 4.14.2..."
  opam switch create 4.14.2 --packages=ocaml-base-compiler.4.14.2 -y
else
  echo "  opam switch 4.14.2 already exists, skipping."
fi
opam switch set 4.14.2 -y
eval "$(opam env)"

# ---------------------------------------------------------------------------
# 3. Install OCaml dependencies
# ---------------------------------------------------------------------------
echo ""
echo "[3/5] Installing Mopsa OCaml dependencies via opam..."
cd "$MOPSA_DIR"
eval "$(opam env)"
opam install . --deps-only -y --no-self-upgrade

# ---------------------------------------------------------------------------
# 4. Configure and build
# ---------------------------------------------------------------------------
echo ""
echo "[4/5] Configuring and building Mopsa (release profile)..."
eval "$(opam env)"
BUILD_STAMP="$MOPSA_DIR/.build_commit"
CURRENT_COMMIT="$(git -C "$MOPSA_DIR" rev-parse HEAD)"
if [[ -f "$MOPSA_DIR/bin/mopsa.exe" && -f "$BUILD_STAMP" && "$(cat "$BUILD_STAMP")" == "$CURRENT_COMMIT" ]]; then
  echo "  Binary already built at $CURRENT_COMMIT, skipping."
else
  ./configure
  dune build @install --profile=release
  echo "$CURRENT_COMMIT" > "$BUILD_STAMP"
fi

# ---------------------------------------------------------------------------
# 4b. Register apron shared libraries with the system linker
# ---------------------------------------------------------------------------
APRON_LIB_DIR="$(find "$HOME/.opam" -name "libpolkaMPQ.so" 2>/dev/null | head -1 | xargs dirname 2>/dev/null || true)"
if [[ -n "$APRON_LIB_DIR" ]]; then
  if [[ "$(cat /etc/ld.so.conf.d/opam-apron.conf 2>/dev/null)" != "$APRON_LIB_DIR" ]]; then
    echo "  Registering apron libs from $APRON_LIB_DIR with ldconfig..."
    echo "$APRON_LIB_DIR" | sudo tee /etc/ld.so.conf.d/opam-apron.conf > /dev/null
    sudo ldconfig
  else
    echo "  apron libs already registered with ldconfig, skipping."
  fi
else
  echo "  WARNING: could not find libpolkaMPQ.so under $HOME/.opam – mopsa.exe may fail at runtime"
fi

# ---------------------------------------------------------------------------
# 5. Expose on PATH
# ---------------------------------------------------------------------------
echo ""
echo "[5/5] Installing PATH wrappers in /usr/local/bin..."

APRON_LIB_DIR="$(find "$HOME/.opam" -name "libpolkaMPQ.so" 2>/dev/null | head -1 | xargs dirname 2>/dev/null || true)"
for binary in mopsa mopsa-c; do
  wrapper="/usr/local/bin/$binary"
  sudo tee "$wrapper" > /dev/null <<EOF
#!/bin/sh
export LD_LIBRARY_PATH="${APRON_LIB_DIR}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$MOPSA_DIR/bin/$binary" "\$@"
EOF
  sudo chmod +x "$wrapper"
  echo "  /usr/local/bin/$binary -> $MOPSA_DIR/bin/$binary"
done

# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------
echo ""
echo "=== Verifying installation ==="
mopsa --help 2>&1 | head -3
echo ""
echo "mopsa-analyzer installed successfully."
echo "  mopsa           : $(command -v mopsa)"
echo "  mopsa-c         : $(command -v mopsa-c)"
echo "  version / commit: $(git -C "$MOPSA_DIR" rev-parse --short HEAD) (branch: $(git -C "$MOPSA_DIR" branch --show-current 2>/dev/null || echo detached))"
