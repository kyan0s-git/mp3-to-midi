#!/bin/sh
# Builds mp3-to-midi from this folder, installs it, and removes everything the build needed.
#   sh setup.sh          install or update
#   sh setup.sh --keep   the same, but keep the build files (faster next time)
#
#   --no-ai (setup.ps1: -NoAI)   leave out the neural models. They take 2 to 6 GB and make the
#                                "balanced" and "max" presets good. Models that are already
#                                installed stay, and are only downloaded again when they change.
#
# The build uses target/, ui/node_modules/ and ui/dist/. They are deleted only after the new
# program has passed its test. If anything fails they stay, so a second try is quick. Rust and
# Node are used if you have them. If not, temporary copies are downloaded into .setup/.
# Your songs and results are kept elsewhere and are not touched.
set -eu

keep=
ai=1
for a in "$@"; do
  case $a in
    --keep) keep=1 ;;
    --no-ai) ai= ;;
    -h | --help) sed -n '2,/^set /{/^set /!s/^# \{0,1\}//p;}' "$0"; exit 0 ;;
    *) echo "Unknown option: $a (try --help)" >&2; exit 2 ;;
  esac
done

die() { printf '\nNot installed: %s\n' "$1" >&2; exit 1; }
step() { printf '\n== %s\n' "$1"; }

cd "$(dirname "$0")"
root=$(pwd -P)
[ -f crates/m2m-app/Cargo.toml ] || die "run this from the mp3-to-midi source folder"
work=$root/.setup # everything this script downloads
case $(uname -s) in
  Darwin) xcode-select -p >/dev/null 2>&1 || die "Apple's command line tools are missing. Run: xcode-select --install" ;;
  Linux) command -v cc >/dev/null || die "a C compiler is missing. Debian/Ubuntu: sudo apt install build-essential. Fedora: sudo dnf install gcc gcc-c++. Arch: sudo pacman -S base-devel" ;;
  *) die "this script is for Mac and Linux. On Windows use setup.ps1" ;;
esac
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
lib=$HOME/.local/lib/mp3-to-midi
bin=$HOME/.local/bin

# --- Rust ---------------------------------------------------------------------------------
mkdir -p "$work"
new_enough() { # cargo program: 1.85 or later
  v=$("$1" --version 2>/dev/null | sed -n 's/^cargo 1\.\([0-9]*\).*/\1/p')
  [ "${v:-0}" -ge 85 ]
}
cargo=$(command -v cargo || echo "$HOME/.cargo/bin/cargo")
export CARGO_HOME="$work/cargo" # downloaded libraries; your own ~/.cargo is not touched
if new_enough "$cargo"; then
  step "Using your Rust ($("$cargo" --version))"
  PATH=$(dirname "$cargo"):$PATH
else
  step "Downloading a temporary copy of Rust"
  export RUSTUP_HOME="$work/rustup" RUSTUP_TOOLCHAIN=stable
  cargo=$CARGO_HOME/bin/cargo
  if ! new_enough "$cargo"; then
    get=https://static.rust-lang.org/rustup/rustup-init.sh
    if command -v curl >/dev/null; then curl --proto '=https' --tlsv1.2 -fsSL "$get" -o "$work/rustup-init.sh"
    else wget -q "$get" -O "$work/rustup-init.sh"; fi || die "Rust could not be downloaded"
    RUSTUP_INIT_SKIP_PATH_CHECK=yes sh "$work/rustup-init.sh" -y -q --no-modify-path \
      --profile minimal --default-toolchain stable >/dev/null || die "Rust could not be set up"
  fi
  PATH=$CARGO_HOME/bin:$PATH
fi

# --- Node ---------------------------------------------------------------------------------
mkdir -p "$work"
export npm_config_cache="$work/npm" npm_config_update_notifier=false
if ! node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 12) ? 0 : 1)' 2>/dev/null; then
  if [ ! -x "$work/node/bin/node" ]; then
    step "Downloading a temporary copy of Node"
    os=$(uname -s | tr '[:upper:]' '[:lower:]')
    case $(uname -m) in arm64 | aarch64) cpu=arm64 ;; *) cpu=x64 ;; esac
    from=https://nodejs.org/dist/latest-v24.x
    file=$(curl -fsSL "$from/SHASUMS256.txt" | grep -o "node-v[0-9.]*-$os-$cpu\.tar\.gz" | head -n 1)
    [ -n "$file" ] || die "Node could not be downloaded"
    rm -rf "$work/node.new"
    mkdir "$work/node.new"
    curl -fsSL "$from/$file" -o "$work/node.tar.gz" || die "Node could not be downloaded"
    tar -xzf "$work/node.tar.gz" -C "$work/node.new" --strip-components 1
    rm "$work/node.tar.gz"
    mv "$work/node.new" "$work/node"
  fi
  PATH=$work/node/bin:$PATH
fi

# --- Build and test -----------------------------------------------------------------------
[ -d ui/dist ] && had_dist=1 || had_dist=
step "Building version $version"
(cd ui && npm ci --no-audit --no-fund --loglevel=error && npm run build --silent) || die "the interface could not be built"
touch crates/m2m-app/build.rs # so that the interface is built in, also on a second try
"$cargo" build --release --locked --quiet || die "the build failed. The build files are kept, so trying again is quick"

step "Testing it"
target/release/mp3-to-midi --version || die "the new program does not start. An older version, if any, is unchanged"
port=17878
M2M_DATA_DIR="$work/jobs" target/release/mp3-to-midi-app --port $port >"$work/app.log" 2>&1 &
pid=$!
ok=
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  sleep 1
  curl -fs --noproxy 127.0.0.1 -o /dev/null "http://127.0.0.1:$port/" && { ok=1; break; }
done
kill "$pid" 2>/dev/null || :
[ -n "$ok" ] || { cat "$work/app.log"; die "the app does not answer. An older version, if any, is unchanged"; }

# --- Neural models ------------------------------------------------------------------------
stamp=1-$(cksum <pyproject.toml | cut -d' ' -f1) # raise the 1 when the list of libraries below changes
py=$lib/py-$stamp
if [ -n "$ai" ] && [ ! -f "$py/ready" ]; then
  python=
  for p in python3 python3.13 python3.12 python3.11 python3.10; do
    "$p" -c 'import sys, venv, ensurepip; sys.exit(not (3, 10) <= sys.version_info < (3, 14))' 2>/dev/null && { python=$p; break; }
  done
  [ -n "$python" ] || die "the neural models need Python 3.10 to 3.13 with venv. Mac: brew install python@3.12. Debian/Ubuntu: sudo apt install python3-venv. Or run: sh setup.sh --no-ai"
  step "Downloading the neural models' libraries (2 to 6 GB)"
  rm -rf "$py"
  mkdir -p "$lib" "$work/src"
  "$python" -m venv "$py"
  pip() { "$py/bin/python" -m pip --disable-pip-version-check install -q --no-cache-dir "$@"; }
  if [ "$(uname -s)" = Linux ] && ! command -v nvidia-smi >/dev/null; then
    pip --index-url https://download.pytorch.org/whl/cpu torch torchaudio || echo "The smaller version for computers without an NVIDIA card is not available. Using the normal one."
  fi
  cp -R pyproject.toml README.md python "$work/src/" # pip leaves files where it builds
  { pip "$work/src[demucs,crepe,beat-this,piano]" && pip --no-deps basic-pitch && pip onnxruntime pretty_midi resampy; } ||
    { rm -rf "$py"; die "the libraries could not be installed. To go without them: sh setup.sh --no-ai"; }
  (cd "$work" && PYTHONPATH="$root/python" PYTHONDONTWRITEBYTECODE=1 "$py/bin/python" -m mp3_to_midi.worker probe >/dev/null) ||
    { rm -rf "$py"; die "the neural models do not work here. To go without them: sh setup.sh --no-ai"; }
  touch "$py/ready"
elif [ -z "$ai" ]; then
  py=$(echo "$lib"/py-*/ready) # already there from before
  py=${py%% *}
  py=${py%/ready}
fi

# --- Install and clean up -----------------------------------------------------------------
step "Installing"
mkdir -p "$lib/program.new" "$bin"
cp target/release/mp3-to-midi target/release/mp3-to-midi-app "$lib/program.new/"
cp -R python "$lib/program.new/"
for p in mp3-to-midi mp3-to-midi-app; do
  cmp -s "target/release/$p" "$lib/program.new/$p" || die "the copy is not complete. An older version, if any, is unchanged"
  {
    echo '#!/bin/sh'
    [ ! -f "$py/ready" ] || echo "export M2M_PYTHON=\"\${M2M_PYTHON:-$py/bin/python}\""
    echo "export M2M_PYTHONPATH=\"\${M2M_PYTHONPATH:-$lib/program/python}\""
    echo "exec \"$lib/program/$p\" \"\$@\""
  } >"$bin/$p.new"
  chmod +x "$bin/$p.new"
done
rm -rf "$lib/program"
mv "$lib/program.new" "$lib/program"
for p in mp3-to-midi mp3-to-midi-app; do mv -f "$bin/$p.new" "$bin/$p"; done
"$bin/mp3-to-midi" --list-components >"$work/components" || die "the installed copy does not work"
for old in "$lib"/py-*; do [ "$old" = "$py" ] || rm -rf "$old"; done

if [ -n "$keep" ]; then
  step "Keeping the build files"
else
  step "Removing the build files and downloads"
  set -- "$work" target ui/node_modules
  [ -n "$had_dist" ] || set -- "$@" ui/dist
  size=$(du -shc "$@" 2>/dev/null | tail -n 1 | cut -f1)
  rm -rf "$@"
  echo "Freed $size"
fi
{ git rev-parse HEAD >.git/setup-installed; } 2>/dev/null || :

printf '\nmp3-to-midi %s is installed.\n  mp3-to-midi-app        opens the app at http://127.0.0.1:7878\n  mp3-to-midi song.mp3   converts one song\n' "$version"
[ -f "$py/ready" ] && echo "The first song is slow, because the models themselves are downloaded then." || echo "The neural models are not installed. To add them: sh setup.sh"
case :$PATH: in
  *":$bin:"*) ;;
  *) printf 'Add it to your PATH first: echo '\''export PATH="$HOME/.local/bin:$PATH"'\'' >> ~/.profile, then log in again.\n' ;;
esac
