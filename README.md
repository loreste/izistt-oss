# izistt

Real-time streaming speech-to-text with language detection for English (including American English), Spanish, French and Haitian Creole, written from scratch in Rust. One multilingual Conformer-CTC model (18M parameters) outputs characters from a shared vocabulary, plus the spoken language.

- Front end: 80-bin log-mel at 25 ms / 10 ms with causal running-mean normalisation, computed incrementally (`src/audio.rs`)
- Model: 4× frame stacking (40 ms steps), then 12 Conformer blocks with d=256 (`src/model.rs`). Attention sees the current 320 ms chunk plus about 5 s of left context, and the depthwise conv is causal. Training uses the same chunk mask, so streaming output is exactly the offline output (a unit test checks this).
- Language ID: a classifier on mean-pooled encoder output, trained jointly and updated live while streaming
- Streaming engine: per-layer key/value and conv caches with a fixed cost per 320 ms chunk (`src/stream.rs`). `stream` and `transcribe` share it.
- Decoding: CTC prefix beam search with a character 6-gram language model per language (interpolated Witten-Bell, built from the training transcripts by `izistt lm`), picked by the detected language (`src/lm.rs`). `transcribe` and `eval` use it when `lm.*.bin` are in the model directory; live `stream` decodes greedily. LM weight and per-character bonus come from `--lm-weight`/`--bonus`, else `<model_dir>/decode`.
- Loss: CTC with a hand-written forward-backward and an analytic gradient (`src/ctc.rs`), plus cross-entropy for language
- Training: AdamW (moments checkpointed, so resuming is seamless; checkpoints are written atomically), gradient accumulation (`--accum`, default 4 batches per update), warmup followed by inverse-sqrt decay, SpecAugment from the second epoch, gradient clipping, length-bucketed batches (`src/train.rs`, `src/data.rs`)
- Runs on Metal (Apple), CUDA or CPU through [candle](https://github.com/huggingface/candle), which is used only for tensors and autograd

## Parakeet engine (recommended)

`izistt` also runs NVIDIA's [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), fine-tuned here for Haitian Creole, in pure Rust (`src/parakeet.rs`). It writes cased, punctuated text with digits, and its language-ID head picks en, es, fr or ht. Any command given a model directory that holds `tokenizer.json` uses it.

| Language | WER | CER | Language ID |
|---|---|---|---|
| Haitian Creole | 9.9% | 2.9% | 100% |
| English | 10.0% | 6.4% | 99.2% |
| Spanish | 4.0% | 1.2% | 100% |
| French | 5.9% | 2.1% | 100% |

Scored with `izistt eval` on samples of the dev sets (every 10th utterance for en/es/fr, every 4th for Creole). References spell numbers out while the model writes digits, which counts against it. The base model scores 99% WER on Creole. On the same clips converted to phone quality (300–3400 Hz, 8 kHz μ-law): en 11.8%, es 4.2%, fr 6.7%, ht 10.7% WER.

```sh
izistt transcribe parakeet-ht clip.wav            # path, language, confidence, text; any length
izistt eval parakeet-ht data/ht/dev.manifest --every 4
ffmpeg -loglevel quiet -f avfoundation -i :0 -ac 1 -ar 16000 -f s16le - | izistt stream parakeet-ht
```

`stream` cuts live audio at pauses (600 ms below the running noise floor; utterances over 30 s are split at their quietest point) and prints `language<TAB>p<TAB>text` for each utterance, typically under a second after the speaker stops. Recognition runs on its own thread, so input is never held up.

`izistt transcribe parakeet-ht clip.wav --format json` adds word times (seconds). `izistt serve parakeet-ht --listen 0.0.0.0:8080` runs an API:

- `POST /v1/listen` with an audio file (any format ffmpeg reads) as the body returns `{"text", "language", "language_confidence", "words": [{"word", "start", "end"}], "duration"}`.
- `GET /v1/listen` as a WebSocket takes binary frames of 16 kHz mono 16-bit little-endian PCM. It sends `{"type": "partial"}` results for the sentence in progress (about once a second, less often if the machine can't keep up) and `{"type": "final"}` when the speaker pauses, each with `start`/`end` from the start of the stream. Send `{"type": "CloseStream"}` to flush the last sentence.
- `GET /health` returns `ok`.

On a GPU the encoder runs in half precision (same accuracy, half the memory). Requests share one model and run one at a time.


To rebuild `parakeet-ht`: download the base model (`model.safetensors`, `tokenizer.json` and the `*_config.json` files from the Hugging Face page above), build the Creole manifests with `ht.sh`, then on a CUDA GPU run `finetune/parakeet_ht.py <root> <base_dir> <out_dir> 4` (torch and transformers ≥ 5.6; ~40 min per epoch on one 96 GB GPU). It trains on Creole plus en/es/fr replay labelled by the base model, keeps the epoch with the best mean WER, and fits `lid.safetensors`.

Model credit: Parakeet TDT 0.6B v3 © NVIDIA, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The fine-tuned weights are a modified version of it.

## Own model

Training data is open (CC BY, or MIT-style for CMU):

| Language | Corpus | Hours (default) |
|---|---|---|
| English (read) | LibriSpeech train-clean-100/360 | 460 |
| American English (conversational/broadcast) | People's Speech, clean subset, 60 of 804 shards (`PS_SHARDS`) | ~600 |
| American English | FLEURS en_us | ~7 |
| Spanish (Spain / Latin America) | Multilingual LibriSpeech + FLEURS es_419 | ~925 |
| French | Multilingual LibriSpeech + FLEURS fr_fr | ~1085 |
| Haitian Creole (read) | CMU LTI Haitian Creole speech databases I and II, plus its synthesis recordings | ~20 |
| Haitian Creole (broadcast) | Radio Haïti-Inter (sample-1), segments with ASR confidence ≥ 0.9; **non-commercial only, see below** | ~45 |

Haitian Creole is added by fine-tuning the three-language model (see *Adding Haitian Creole* below). Its dev set is CMU speakers held out of training, with human transcripts. The Radio Haïti-Inter transcripts were produced by ASR, so its test score is only a rough guide.

Data credits: Haitian Creole speech data © 2010 Language Technologies Institute, Carnegie Mellon University (CMU LTI Haitian Creole Data licence, DIPLOMAT project); used as-is apart from segmentation and text normalisation. Radio Haïti-Inter (sample-1): annotations by Université d'Orléans & Université Grenoble Alpes (ANR project CREAM), doi:10.5281/zenodo.17818122. Its paper (LREC 2026) states that the recordings are licensed CC BY-NC-SA 4.0 by Duke University and the annotations under the same licence, although Zenodo shows CC BY 4.0. Treat it as non-commercial: `finetune/parakeet_ht.py` leaves it out of training, so the Parakeet model can be used commercially.

Transcripts that contain digits are skipped, because a character model can't learn how numbers are spoken.

## Use

Requires `ffmpeg` on PATH. It decodes all audio.

```sh
cargo build --release --features metal          # or --features cuda, or neither for CPU
./data.sh data                                   # ~97 GB download; needs python3 + pyarrow for People's Speech
for m in data/*.manifest; do ./target/release/izistt prep "$m" "${m%.manifest}"; done   # ~2000x realtime
./target/release/izistt train data/train data/dev model        # resumable: rerun to continue
./target/release/izistt lm data/train model                    # language models for beam-search decoding
for l in en en_us es fr; do ./target/release/izistt eval model data/dev.$l; done        # CER / WER / language accuracy

./target/release/izistt transcribe model clip.wav other.mp3    # path, language, confidence, text

# live microphone (macOS); on Linux use: -f pulse -i default
ffmpeg -loglevel quiet -f avfoundation -i :0 -ac 1 -ar 16000 -f s16le - | ./target/release/izistt stream model
```

`stream` prints text as it is recognised (latency is one 320 ms chunk plus compute) and prints `[language: xx p]` on stderr whenever the detected language changes. When input ends, it reports how much faster than realtime it ran.

Manifest format: `audio_path<TAB>lang<TAB>transcript` with lang `en`, `es`, `fr` or `ht`.

### Adding Haitian Creole

Fine-tune the trained three-language model. Loading it grows the output layers for the new character (`ò`) and language, keeping everything already learned. Unpack the downloads into `data/ht/cmu` (CMU `cmu_haitian_speech{,2}`, from speech.cs.cmu.edu/haitian/speech) and `data/ht/radio/{rec,tx}` (Radio Haïti-Inter recordings.zip and transcriptions.zip, from doi:10.5281/zenodo.17818122), then:

```sh
./ht.sh data/ht                       # manifests; mixes in ~30 h each of en/es/fr so nothing is forgotten
for p in ft_train ft_dev dev radio_test; do ./target/release/izistt prep data/ht/$p.manifest data/ht/$p; done
mkdir ft && cp model/model.safetensors ft/
./target/release/izistt train data/ht/ft_train data/ht/ft_dev ft --epochs 2 --lr 5e-4 --warmup 500
./target/release/izistt lm data/ht/ft_train ft && cp model/lm.{en,es,fr}.bin model/decode ft/   # Creole LM; keep the full en/es/fr LMs
./target/release/izistt eval ft data/ht/dev                     # held-out speakers and sentences
```

A dry run (two epochs from an early checkpoint, ~15 min on one RTX PRO 6000) reached 9.0% CER / 25% WER on Creole with the LM (14.5% / 51% without) and cost en/es/fr at most about 1 point of CER.

`--batch-frames` (default 5000 = 50 s of audio per step, sized for 24 GB of unified memory) sets memory use. Raise it on bigger GPUs.

Tests: `cargo test --release` covers:
- CTC against a brute-force enumeration and finite differences
- streaming features vs one-shot features
- streaming model vs batch model
- the text codec, including chunked decoding
- the language model (normalisation) and beam search (LM fixes an acoustically ambiguous character)

## Licence

[CC BY 4.0](LICENSE), the same licence as the Parakeet TDT 0.6B v3 model it runs: use, change and redistribute it for any purpose, including commercially, with credit to izistt (and to NVIDIA for Parakeet, and to the data sources above for anything trained on them).
