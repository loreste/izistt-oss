#!/usr/bin/env bash
# Haitian Creole manifests. Expects the downloads unpacked under data/ht (see README):
#   cmu/cmu_haitian_speech{,2}  CMU LTI Haitian Creole speech, read, human transcripts
#   radio/{rec,tx}              Radio Haïti-Inter (sample-1), broadcast, ASR transcripts
# Writes data/ht/{train,dev,radio_test}.manifest. Dev is CMU speakers held out of training
# (human transcripts); radio_test uses ASR references, so treat its score as a rough guide.
set -euo pipefail
D=${1:-data/ht}
python3 -I - "$D" <<'EOF'
import csv, glob, os, re, sys, wave, zlib
d = sys.argv[1]
MIN_CONF = 0.9   # Radio segments below this ASR confidence are dropped
MAX_SEC = 25     # training skips longer utterances anyway
rows = []  # (split, path, text)

def line(split, path, text):
    text = " ".join(text.split())
    if text:
        rows.append((split, os.path.realpath(path), text))

# CMU: ( ID " text " ) lines; speaker = first two characters of the id. ~10% of speakers are dev.
for corpus in ("cmu_haitian_speech", "cmu_haitian_speech2"):
    root = f"{d}/cmu/{corpus}"
    for m in re.finditer(r'\(\s*(\S+)\s+"(.*)"\s*\)', open(f"{root}/etc/txt.done.data", encoding="utf-8").read()):
        utt, text = m.groups()
        wav = f"{root}/wav/{utt}.wav"
        if os.path.exists(wav):
            held_out = zlib.crc32(f"{corpus}/{utt[:2]}".encode()) % 10 == 0
            line("dev" if held_out else "train", wav, text)
# CMU single-speaker synthesis recordings: training only.
synth = f"{d}/cmu/cmu_haitian_speech/synth"
for m in re.finditer(r'\(\s*(\S+)\s+"(.*)"\s*\)', open(f"{synth}/etc/txt.done.data", encoding="utf-8").read()):
    wav = f"{synth}/wav/{m.group(1)}.wav"
    if os.path.exists(wav):
        line("train", wav, m.group(2))

# Radio: cut each confident segment out of its recording (16 kHz mono PCM wav).
for split, dest in (("train", "train"), ("val", "train"), ("test", "radio_test")):
    os.makedirs(f"{d}/radio/seg/{split}", exist_ok=True)
    for f in sorted(glob.glob(f"{d}/radio/tx/transcriptions/{split}/*.csv")):
        segs = [r for r in csv.DictReader(open(f, encoding="utf-8"))
                if float(r["confidence"]) >= MIN_CONF and 0 < int(r["segment_end"]) - int(r["segment_start"]) <= MAX_SEC * 1000]
        if not segs:
            continue
        rec = f"{d}/radio/rec/recordings/{split}/{segs[0]['recording_id']}.wav"
        with wave.open(rec) as w:
            params, rate = w.getparams(), w.getframerate()
            pcm = w.readframes(w.getnframes())
        width = params.sampwidth * params.nchannels
        for r in segs:
            seg = f"{d}/radio/seg/{split}/{r['recording_id']}_{r['segment_start']}.wav"
            if not os.path.exists(seg):
                a, b = (int(r[k]) * rate // 1000 * width for k in ("segment_start", "segment_end"))
                with wave.open(seg + ".tmp", "wb") as o:
                    o.setparams(params)
                    o.writeframes(pcm[a:b])
                os.rename(seg + ".tmp", seg)
            line(dest, seg, r["hypothesis"])
# CMU speakers all read from one pool of ~2,000 sentences, so held-out speakers alone don't
# make an honest test: training also drops every sentence that appears in an evaluation set.
key = lambda t: "".join(c for c in t.lower() if c.isalpha() or c == " ").split()
held = {tuple(key(t)) for split, _, t in rows if split != "train"}
for split in ("train", "dev", "radio_test"):
    with open(f"{d}/{split}.manifest", "w", encoding="utf-8") as f:
        for s, path, t in rows:
            if s == split and not (s == "train" and tuple(key(t)) in held):
                f.write(f"{path}\tht\t{t}\n")
EOF
# Fine-tuning set: Creole plus ~30 h per existing language (7,500 utterances at ~14 s average),
# so the model keeps what it knows. Its dev set adds every 4th main dev utterance to watch for forgetting.
for l in en es fr; do awk -F'\t' -v l="$l" 'BEGIN { srand(1) } $2 == l { print rand() "\t" $0 }' data/train.manifest | sort -k1,1 | awk 'NR <= 7500' | cut -f2-; done > "$D/replay.manifest"
cat "$D/train.manifest" "$D/replay.manifest" > "$D/ft_train.manifest"
{ cat "$D/dev.manifest"; awk 'NR % 4 == 0' data/dev.manifest; } > "$D/ft_dev.manifest"
wc -l "$D"/{train,dev,radio_test,replay,ft_train,ft_dev}.manifest
