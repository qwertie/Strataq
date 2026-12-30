#!/usr/bin/env bash
# Prepares the other two programs of the comparison in the work folder. Only strata-profile starts a model.
#   prepare.sh programs       download llama.cpp and Strata (official builds, about 1.4 GB) and make them run on NixOS
#   prepare.sh strata-nc      build the Strata program that reads Mistral 5 Nano GGUFs (needs a free PC: 8 GB of RAM)
#   prepare.sh strata-profile let that program learn Mistral 5 Nano's popular experts (loads the model on both cards)
#   prepare.sh strata-qwen4   let Strata prepare Qwen4-35B (needs read access to the model, and about 35 GB of disk)
# WORK=DIR chooses the work folder (default: ../bench-3way beside the checkout), MODELS=DIR the models' folder.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
checkout=$(cd "$here/../../.." && pwd)
WORK=${WORK:-$checkout/../bench-3way}
MODELS=${MODELS:-/var/lib/strataq/models}
STRATA_COMMIT=464a7bde8
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd) && cd "$WORK"

programs() {
  local llama=https://github.com/ggml-org/llama.cpp/releases/download/b13743
  local strata=https://github.com/Niko1221/Strata/releases/download/v0.2.44
  unpack llama 1 $llama/llama-b13743-bin-ubuntu-cuda-13.5-x64.tar.gz \
    a0976811169a5bf1cc20bf7dcce5b505cf89d06b640efa2c91035da586b0b0e9
  unpack llama-cudart 1 $llama/cudart-llama-b13743-bin-ubuntu-cuda-13.5-x64.tar.gz \
    56a8663c5a02b0fe30c01ec2c632459091d9e334fcadd4535e950716ca969715
  unpack strata-control 0 $strata/strata-control-0.1.96-linux-x86_64.tar.gz \
    44ed657d2937d18c30d934616429eb80455b0022ce7f9cb01dc7719a65bfdc88
  [ ! -e /etc/NIXOS ] || patch_for_nixos
}

# unpack FOLDER STRIPPED_LEVELS URL SHA256: downloads and checks an archive, unless FOLDER is there already
unpack() {
  local archive=dl/${3##*/}
  [ ! -d "$1" ] || { echo "$1: already there"; return; }
  mkdir -p dl
  [ -f "$archive" ] || { curl -fL --retry 5 -o "$archive.part" "$3" && mv "$archive.part" "$archive"; }
  echo "$4  $archive" | sha256sum -c
  rm -rf "$1.part" && mkdir "$1.part"
  tar -xzf "$archive" -C "$1.part" --strip-components="$2" --no-same-owner
  mv "$1.part" "$1"
}

# NixOS has no system loader or libraries where ordinary Linux programs look for them
patch_for_nixos() {
  local tools patchelf glibc libs file
  tools=$(nix build --no-link --print-out-paths --inputs-from "path:$(flake_folder)" nixpkgs#patchelf \
    nixpkgs#gcc.cc.lib nixpkgs#glibc.out nixpkgs#openssl.out nixpkgs#zlib.out)
  patchelf=$(grep patchelf <<<"$tools")/bin/patchelf glibc=$(grep glibc <<<"$tools")/lib
  libs="\$ORIGIN:\$ORIGIN/../lib:$WORK/llama-cudart:/run/opengl-driver/lib"
  for file in $(grep -v patchelf <<<"$tools"); do libs+=:$file/lib; done
  write_wrapper "$glibc" "$(grep -- '-lib$' <<<"$tools")/lib:$(grep zlib <<<"$tools")/lib"
  while read -r file; do
    # (a script or data file is not an ELF file, and a library has no loader)
    "$patchelf" --print-rpath "$file" >/dev/null 2>&1 || continue
    "$patchelf" --set-rpath "$libs" "$file"
    "$patchelf" --set-interpreter "$glibc/ld-linux-x86-64.so.2" "$file" 2>/dev/null || true
  done < <(find llama llama-cudart -type f \( -perm -u+x -o -name '*.so*' \))
}

# Strata comes with its own Python, and downloads its engine and checks its signature, so neither can be patched.
# This program runs a command with the usual loader in /lib64, which only that command sees.
#   write_wrapper GLIBC_LIBRARIES OTHER_LIBRARIES
write_wrapper() {
  mkdir -p lib64 && ln -sfn "$1/ld-linux-x86-64.so.2" lib64/ld-linux-x86-64.so.2
  cat >with-usual-loader <<WRAPPER
#!/usr/bin/env bash
export LD_LIBRARY_PATH=/run/opengl-driver/lib:$2
exec unshare --user --map-current-user --keep-caps --mount \\
  bash -c 'mount --bind "$WORK/lib64" /lib64 && exec "\$@"' - "\$@"
WRAPPER
  chmod +x with-usual-loader
}

strata-nc() {
  need_ram 12
  [ -f devenv.sh ] || nix print-dev-env "path:$(flake_folder)" >devenv.sh
  rm -rf strata-src && mkdir strata-src
  git -C "$checkout/../Strata" archive $STRATA_COMMIT engine | tar -x -C strata-src
  set +u; source devenv.sh; set -u
  cmake -S strata-src/engine/src/nemochonk -B strata-nc.build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86
  nice -n 19 cmake --build strata-nc.build --target strata-nemochonk -j 4
  mkdir -p strata-nc && cp strata-nc.build/strata-nemochonk strata-nc/
}

strata-profile() {
  local name=Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE
  need_ram 34
  # (none of the comparison's prompts, so that Strata does not know those in advance)
  CUDA_DEVICE_ORDER=PCI_BUS_ID strata-nc/strata-nemochonk --model "$MODELS/$name-F32/$name-00001-of-00002.gguf" \
    --gpus 1 --gpu-ids 1 --peer-device 0 --peer-direct 1 --ctx 8192 --gen 1500 \
    --expert-profile strata-nc/mistral.eprof \
    --chat "Describe how a small town prepares for a winter storm. Then write a Python class for a bank account with \
tests, and explain in German how bread is baked."
  ls -la strata-nc/mistral.eprof
}

strata-qwen4() {
  local name=Qwen4-35B-A3B-Unbound-Q6_K-Paired drafter=mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf
  local model=$MODELS/$name
  [ -r "$model/$name-00001-of-00002.gguf" ] || { echo "Can't read $model" >&2; exit 1; }
  need_ram 12
  mkdir -p strata-install
  # Strata runs the user's own file as the closest size it publishes, another Q6_K fine-tune
  [ -e with-usual-loader ] || printf '#!/bin/sh\nexec "$@"\n' >with-usual-loader && chmod +x with-usual-loader
  # STRATA_CONTROL_INSTALL: as Strata's app runs it, with the Python packages that come with it
  (cd strata-control && XDG_DATA_HOME=$WORK/strata-home XDG_CONFIG_HOME=$WORK/strata-home/config \
    STRATA_CONTROL_INSTALL=1 STRATA_INSTALL_DIR=$WORK/strata-install CUDA_DEVICE_ORDER=PCI_BUS_ID \
    ../with-usual-loader python/bin/python3 setup.py --setup --yes --no-start \
    --family qwen4-35b-a3b --model AD-Uncensored-Q6_K --custom-label Unbound-Q6_K-Paired \
    --gguf-dir "$model/$name-00001-of-00002.gguf" --gguf-file "shard1=$model/$name-00001-of-00002.gguf" \
    --gguf-file "shard2=$model/$name-00002-of-00002.gguf" --gguf-file "mtp=$model/$drafter" --mtp on \
    --vision no --parallel 1 --gpus 0,1 --context 32768 --data-dir "$WORK/strata-data")
  # Setup writes only the first card for this model, whatever --gpus says; Strata's server can split it over both
  sed 's/^ "gpu": 0,$/ "gpu": [0, 1],\n "layer_split": "auto",/' strata-install/strata-*custom-*.json \
    >strata-qwen4.json
  grep -q '"layer_split"' strata-qwen4.json || {
    rm strata-qwen4.json; echo "Setup did not write the cards as expected: see strata-install." >&2; exit 1; }
}

need_ram() {
  local free=$(( $(awk '/MemAvailable/ { print $2 }' /proc/meminfo) / 1048576 ))
  (( free >= $1 )) && return
  echo "Only $free GiB of RAM are free, and this needs $1. Stop other programs first." >&2
  exit 1
}

# A copy of the checkout's flake by itself: in the checkout, Nix would copy gigabytes of builds
flake_folder() {
  mkdir -p flake && cp "$checkout"/flake.{nix,lock} flake/ && echo "$WORK/flake"
}

case ${1:-} in
  programs | strata-nc | strata-profile | strata-qwen4) "$1" ;;
  *) sed -n '2,7s/^# \?//p' "$here/prepare.sh"; exit 1 ;;
esac
