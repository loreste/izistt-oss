#!/usr/bin/env bash
# Download open corpora and write manifests (audio_path<TAB>lang<TAB>transcript):
#   en     LibriSpeech                     openslr.org/12        CC BY 4.0
#   en_us  People's Speech (clean)         MLCommons, HF         CC BY
#          FLEURS en_us                    google/fleurs, HF     CC BY 4.0
#   es/fr  Multilingual LibriSpeech        openslr.org/94        CC BY 4.0
#          FLEURS es_419 / fr_fr           google/fleurs, HF     CC BY 4.0
# Outputs: train.manifest, dev.<lang>.manifest, dev.manifest (all langs).
# Usage: ./data.sh [data_dir]   (~95 GB download; trim with the env vars below)
set -euo pipefail
D=${1:-data}
ENGLISH_SETS=${ENGLISH_SETS:-"train-clean-100 train-clean-360"}
MLS_LANGS=${MLS_LANGS:-"spanish french"}
PS_SHARDS=${PS_SHARDS:-60} # of 804 People's Speech shards, ~0.5 GB / ~10 h each
HF=https://huggingface.co/datasets
mkdir -p "$D"

fetch() { # url -> extract tarball into $D once
  local name; name=$(basename "$1")
  [ -e "$D/.$name.done" ] && return
  curl -fL --speed-limit 1024 --speed-time 60 --retry 5 -C - -o "$D/$name" "$1"
  tar -xzf "$D/$name" -C "$D" && rm "$D/$name" && touch "$D/.$name.done"
}

libri() { # split
  fetch "https://www.openslr.org/resources/12/$1.tar.gz"
  find "$D/LibriSpeech/$1" -name '*.trans.txt' -print0 | while IFS= read -r -d '' f; do
    awk -v d="$(dirname "$f")" '{id=$1; $1=""; sub(/^ /,""); print d"/"id".flac\ten\t"$0}' "$f"
  done
}

code() { case $1 in spanish) echo es ;; french) echo fr ;; esac; }

mls() { # language split
  fetch "https://dl.fbaipublicfiles.com/mls/mls_${1}_opus.tar.gz"
  local r="$D/mls_${1}_opus/$2"
  awk -F'\t' -v d="$r/audio" -v l="$(code "$1")" '{split($1,p,"_"); print d"/"p[1]"/"p[2]"/"$1".opus\t"l"\t"$2}' "$r/transcripts.txt"
}

fleurs() { # locale split
  local r="$D/fleurs_$1"
  if [ ! -e "$r/.$2.done" ]; then
    mkdir -p "$r"
    curl -fL --speed-limit 1024 --speed-time 60 --retry 5 -o "$r/$2.tsv" "$HF/google/fleurs/resolve/main/data/$1/$2.tsv"
    curl -fL --speed-limit 1024 --speed-time 60 --retry 5 "$HF/google/fleurs/resolve/main/data/$1/audio/$2.tar.gz" | tar -xz -C "$r"
    touch "$r/.$2.done"
  fi
  awk -F'\t' -v d="$r/$2" -v l="${1:0:2}" '{print d"/"$2"\t"l"\t"$3}' "$r/$2.tsv"
}

peoples() { # repo path of one parquet shard; audio is embedded, so unpack it to flac files
  local out; out="$D/peoples_speech/$(basename "$1" .parquet)"
  if [ ! -e "$out.manifest" ]; then
    mkdir -p "$out"
    curl -fL --speed-limit 1024 --speed-time 60 --retry 5 -C - -o "$out.parquet" "$HF/MLCommons/peoples_speech/resolve/main/$1"
    python3 -I - "$out.parquet" "$out" > "$out.tmp" <<'EOF'
import sys, pyarrow.parquet as pq
src, out = sys.argv[1:]
n = 0
for b in pq.ParquetFile(src).iter_batches(columns=["audio", "text"], batch_size=256):
    for audio, text in zip(b.column("audio").to_pylist(), b.column("text").to_pylist()):
        path = f"{out}/{n}.flac"
        n += 1
        with open(path, "wb") as f:
            f.write(audio["bytes"])
        print(f"{path}\ten\t{' '.join(text.split())}")
EOF
    mv "$out.tmp" "$out.manifest" && rm "$out.parquet"
  fi
  cat "$out.manifest"
}

{ for s in $ENGLISH_SETS; do libri "$s"; done
  for i in $(seq 0 $((PS_SHARDS - 1))); do peoples "$(printf 'clean/train-%05d-of-00804.parquet' "$i")"; done
  for loc in en_us es_419 fr_fr; do fleurs "$loc" train; done
  for l in $MLS_LANGS; do mls "$l" train; done; } > "$D/train.manifest"

# Dev sets: every 3rd utterance keeps evaluation quick.
every3() { awk 'NR%3==0'; }
libri dev-clean | every3 > "$D/dev.en.manifest"
{ fleurs en_us dev; peoples validation/validation-00000-of-00005.parquet | every3; } > "$D/dev.en_us.manifest"
for l in $MLS_LANGS; do { mls "$l" dev | every3; fleurs "$( [ "$l" = spanish ] && echo es_419 || echo fr_fr )" dev; } > "$D/dev.$(code "$l").manifest"; done
cat "$D"/dev.*.manifest > "$D/dev.manifest"
wc -l "$D"/*.manifest
