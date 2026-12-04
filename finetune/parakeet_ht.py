#!/usr/bin/env python3
"""Fine-tune Parakeet TDT 0.6B v3 for Haitian Creole while keeping English, Spanish and French,
then fit a language-ID head on its encoder. Needs a CUDA GPU, torch, and transformers >= 5.6.

    python3 parakeet_ht.py <root> <base_model_dir> <out_dir> [epochs]

<root> holds manifests/{train,dev,replay,dev_main}.manifest (audio_path<TAB>lang<TAB>text, from
ht.sh and data.sh; paths relative to <root>, or absolute), plus any manifests/ht_*.manifest with
more Creole training data. <out_dir> gets the same files as the base model (model.safetensors,
tokenizer.json, ...) plus lid.safetensors, ready for `izistt`.

- Radio Haiti-Inter clips (paths containing /radio/) are not trained on: the recordings are
  CC BY-NC-SA 4.0 (Duke University), so a model trained on them can't be used commercially.
- Training audio is augmented: other speakers or white noise mixed in, and phone-band audio.
- GPU memory is capped (GPU_FRACTION) so the job can share a GPU with other work.

- Creole transcripts are put in sentence case, since CMU has some all-caps lines and the radio
  data is lowercase without punctuation; the model otherwise writes cased, punctuated text.
- The en/es/fr replay audio is trained on the base model's own transcripts, so the model keeps
  its style and what it knows.
- Scores use the same normalisation as `izistt eval`: lowercase, letters and apostrophes only.
"""
import os, random, re, subprocess, sys, time
from multiprocessing import Pool

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoProcessor, ParakeetForTDT

ROOT, BASE, OUT = sys.argv[1:4]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
LR, WARMUP = 5e-5, 500
GPU_FRACTION = float(os.environ.get("GPU_FRACTION", "0.3"))  # of the GPU's memory this job may use
BATCH_SECONDS = 240 * GPU_FRACTION  # padded audio per batch
# The TDT loss holds batch x encoder steps x (tokens + 1) x vocab logits several times over,
# so training batches are also capped on steps x tokens; ~300k cells fit in 96 GB.
BATCH_CELLS = int(300_000 * GPU_FRACTION)
MAX_TOKENS_PER_SECOND = 10  # more means a transcript that doesn't match its audio
LANGS = ["en", "es", "fr", "ht"]
CHARS = set(" 'abcdefghijklmnopqrstuvwxyzàâäæçéèêëîïôöœùûüÿñáíóúò")
torch.manual_seed(0)
random.seed(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def decode(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def read(name):
    rows = [l.rstrip("\n").split("\t", 2) for l in open(f"{ROOT}/manifests/{name}.manifest", encoding="utf-8")]
    return [(p if os.path.isabs(p) else f"{ROOT}/{p}", lang, text) for p, lang, text in rows]


def sentence_case(t):
    t = " ".join(t.split())
    if t.isupper() or t.islower():
        t = t.lower()
        t = t[:1].upper() + t[1:]
    return t if re.search(r"[.!?]$", t) else t + "."


def normalise(t):
    t = t.lower().replace("’", "'").replace("‘", "'").replace("`", "'").replace("-", " ")
    return " ".join("".join(c if c in CHARS else (" " if c.isspace() else "") for c in t).split())


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def power(x):
    return float(np.mean(x * x)) + 1e-10


def phone(a):
    """Telephone channel: 300-3400 Hz band, 8-bit mu-law."""
    f = np.fft.rfft(a)
    hz = np.fft.rfftfreq(len(a), 1 / 16000)
    a = np.fft.irfft(f * ((hz >= 300) & (hz <= 3400)), len(a)).astype(np.float32)
    a = a / max(1e-6, float(np.abs(a).max()))
    y = np.sign(a) * np.log1p(255 * np.abs(a)) / np.log(256)
    y = np.round(y * 127) / 127
    return (np.sign(y) * np.expm1(np.abs(y) * np.log(256)) / 255).astype(np.float32)


def augment(a, pool):
    """Random noise and channel, so the model holds up off clean recordings."""
    r = random.random()
    if r < 0.3:  # 1-3 other speakers, 0-20 dB below
        noise = sum(np.resize(random.choice(pool), len(a)) for _ in range(random.randint(1, 3)))
        a = a + noise * np.sqrt(power(a) / power(noise) / 10 ** (random.uniform(0, 20) / 10))
    elif r < 0.45:  # white noise, 5-30 dB below
        noise = np.random.standard_normal(len(a)).astype(np.float32)
        a = a + noise * np.sqrt(power(a) / power(noise) / 10 ** (random.uniform(5, 30) / 10))
    if random.random() < 0.2:
        a = phone(a)
    return (a / max(1.0, float(np.abs(a).max()))).astype(np.float32)


def batches(items, seconds=BATCH_SECONDS, tokens=None):
    """Length-sorted batches of indices whose padded duration stays under `seconds` and, given
    per-item token counts, whose padded steps x tokens stays under BATCH_CELLS."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    out, cur, max_tok = [], [], 0
    for i in order:
        sec = len(items[i][0]) / 16000
        tok = max(max_tok, tokens[i]) if tokens else 0
        if cur and (sec * (len(cur) + 1) > seconds or (tokens and (len(cur) + 1) * (sec * 12.5 + 1) * (tok + 1) > BATCH_CELLS)):
            out.append(cur)
            cur, tok = [], tokens[i] if tokens else 0
        cur.append(i)
        max_tok = tok
    return out + [cur] if cur else out


@torch.no_grad()
def transcribe(audio):
    model.eval()
    texts = [None] * len(audio)
    for b in batches([(a,) for a in audio], 600):
        inp = proc([audio[i] for i in b], sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(**inp)
        ids = getattr(ids, "sequences", ids)
        for i, t in zip(b, proc.batch_decode(ids, skip_special_tokens=True)):
            texts[i] = t
    return texts


def score(rows, audio):
    hyps = transcribe(audio)
    out = {}
    for (_, lang, want), hyp in zip(rows, hyps):
        h, w = normalise(hyp), normalise(want)
        e = out.setdefault(lang, [0, 0, 0, 0])
        e[0] += edits(h, w); e[1] += len(w); e[2] += edits(h.split(), w.split()); e[3] += len(w.split())
    return {l: (100 * e[0] / max(e[1], 1), 100 * e[2] / max(e[3], 1)) for l, e in sorted(out.items())}


log("decoding audio")
extra = sorted(f[:-9] for f in os.listdir(f"{ROOT}/manifests") if f.startswith("ht_") and f.endswith(".manifest"))
train_ht = [r for r in read("train") if "/radio/" not in r[0]] + [r for name in extra for r in read(name)]
replay, dev = read("replay"), read("dev") + read("dev_main")
log(f"Creole training manifests: train (without radio) + {extra}")
with Pool(min(64, os.cpu_count())) as pool:
    a_ht, a_replay, a_dev = (pool.map(decode, [r[0] for r in rows], chunksize=64) for rows in (train_ht, replay, dev))
log(f"{len(a_ht)} Creole, {len(a_replay)} replay, {len(a_dev)} dev utterances")
torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
proc = AutoProcessor.from_pretrained(BASE)
model = ParakeetForTDT.from_pretrained(BASE, use_kernels=False).cuda()

log("base model:", score(dev, a_dev))
labels = os.path.join(OUT, "replay_labels.txt")
os.makedirs(OUT, exist_ok=True)
if os.path.exists(labels):
    replay_text = open(labels, encoding="utf-8").read().split("\n")[: len(replay)]
else:
    replay_text = transcribe(a_replay)
    open(labels, "w", encoding="utf-8").write("\n".join(replay_text))
log("replay labelled")

items = [(a, sentence_case(t)) for a, (_, _, t) in zip(a_ht, train_ht)] + [(a, t) for a, t in zip(a_replay, replay_text) if t.strip()]
n_tok = [len(proc.tokenizer(t).input_ids) for _, t in items]
keep = [i for i, (a, _) in enumerate(items) if n_tok[i] <= MAX_TOKENS_PER_SECOND * len(a) / 16000]
log(f"dropped {len(items) - len(keep)} utterances with more than {MAX_TOKENS_PER_SECOND} tokens per second")
items, n_tok = [items[i] for i in keep], [n_tok[i] for i in keep]
plan = batches(items, tokens=n_tok)
noise_pool = [a for a, _ in items]
log(f"{len(plan)} batches per epoch, largest {max(len(b) for b in plan)} utterances")
steps = EPOCHS * len(plan)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / WARMUP, max(0.0, (steps - s) / (steps - WARMUP))))
best = None
for epoch in range(EPOCHS):
    model.train()
    random.shuffle(plan)
    t0, total = time.time(), 0.0
    for n, b in enumerate(plan):
        inp = proc([augment(items[i][0], noise_pool) for i in b], text=[items[i][1] for i in b], sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inp).loss
        if not torch.isfinite(loss):
            log("skipping non-finite loss"); opt.zero_grad(); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        total += loss.item()
        if n % 200 == 0:
            log(f"epoch {epoch} batch {n}/{len(plan)} loss {total / (n + 1):.3f} lr {sched.get_last_lr()[0]:.2e} {(n + 1) / (time.time() - t0):.2f} batch/s")
    s = score(dev, a_dev)
    mean_wer = sum(w for _, w in s.values()) / len(s)
    log(f"epoch {epoch} done:", {l: f"CER {c:.2f}% WER {w:.2f}%" for l, (c, w) in s.items()}, f"mean WER {mean_wer:.2f}%")
    if best is None or mean_wer < best:
        best = mean_wer
        model.save_pretrained(OUT)
        proc.save_pretrained(OUT)
        log("saved")

# Language ID: logistic regression on the mean encoder output, from up to 3,000 training
# utterances per language; checked on the dev sets.
model = ParakeetForTDT.from_pretrained(OUT, use_kernels=False).cuda().eval()


@torch.no_grad()
def pooled(audio):
    out = []
    for b in batches([(a,) for a in audio], 600):
        inp = proc([audio[i] for i in b], sampling_rate=16000, return_tensors="pt").to("cuda")
        enc = model.encoder(input_features=inp.input_features, attention_mask=inp.attention_mask)
        m = enc.attention_mask.unsqueeze(-1).float()
        out += list(zip(b, ((enc.last_hidden_state * m).sum(1) / m.sum(1)).float().cpu()))
    return torch.stack([v for _, v in sorted(out, key=lambda x: x[0])])


pool_rows = [(a, r[1]) for a, r in zip(a_ht + a_replay, train_ht + replay)]
random.shuffle(pool_rows)
per_lang = {l: [a for a, lang in pool_rows if lang == l][:3000] for l in LANGS}
x = torch.cat([pooled(v) for v in per_lang.values()]).cuda()
y = torch.cat([torch.full((len(v),), i) for i, v in enumerate(per_lang.values())]).cuda()
head = torch.nn.Linear(x.shape[1], len(LANGS)).cuda()
lid_opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-2)
weights = (len(y) / torch.bincount(y, minlength=len(LANGS)).clamp(min=1).float()).cuda()  # balance languages
for _ in range(2000):
    lid_opt.zero_grad()
    torch.nn.functional.cross_entropy(head(x), y, weight=weights).backward()
    lid_opt.step()
xd, yd = pooled(a_dev).cuda(), torch.tensor([LANGS.index(r[1]) for r in dev]).cuda()
pred = head(xd).argmax(1)
log("language ID on dev:", {l: f"{100 * (pred[yd == i] == i).float().mean().item():.1f}%" for i, l in enumerate(LANGS) if (yd == i).any()})
save_file({"weight": head.weight.detach().cpu().contiguous(), "bias": head.bias.detach().cpu().contiguous()}, os.path.join(OUT, "lid.safetensors"))
log("FINETUNE COMPLETE")
