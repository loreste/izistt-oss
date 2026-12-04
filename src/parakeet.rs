//! NVIDIA Parakeet TDT 0.6B v3 (CC BY 4.0; English, Spanish, French and 22 other European
//! languages, with punctuation and capitals): FastConformer encoder and token-and-duration
//! transducer, run with candle. Weights and tokenizer are the Hugging Face release
//! (nvidia/parakeet-tdt-0.6b-v3: model.safetensors, tokenizer.json) in one directory.
use crate::{
    audio::SAMPLE_RATE,
    text::{self, LANGS},
};
use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear, VarBuilder, conv2d, embedding, layer_norm, linear, linear_no_bias, ops};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{f64::consts::PI, path::Path};

const N_MELS: usize = 128;
const N_FFT: usize = 512;
const WIN: usize = 400;
const HOP: usize = 160; // 10 ms frames; the encoder outputs one step per 8 (80 ms)
const D_MODEL: usize = 1024;
const HEADS: usize = 8;
const LAYERS: usize = 24;
const PRED: usize = 640; // prediction and joint network width
const BLANK: u32 = 8192;
const DURATIONS: usize = 5; // the joint also predicts how many steps to advance: 0..=4
const MAX_SYMBOLS: usize = 10; // tokens per encoder step before forcing an advance
// Dither, as in training (NeMo: Gaussian, 1e-5). Without it, bands with no signal (above 4 kHz
// in phone audio) hold only rounding noise, which normalisation blows up to +-20, and the
// model can drop whole utterances.
const DITHER: f64 = 1e-5;

/// Log-mel features as the reference extractor computes them: pre-emphasis, centred 512-point
/// STFT with a 400-sample Hann window, 128 Slaney mel bands, log, then per-band normalisation
/// over the utterance. Returns [frames, N_MELS] row-major. `dither` is the Gaussian noise level
/// added first (DITHER; 0 matches the transformers extractor exactly).
pub fn features(pcm: &[f32], dither: f64) -> Vec<f32> {
    let frames = pcm.len() / HOP;
    if frames < 2 {
        return vec![];
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let pcm: Vec<f32> = pcm.iter().map(|&s| s + (dither * (-2.0 * uniform().ln()).sqrt() * (2.0 * PI * uniform()).cos()) as f32).collect();
    let mut x = vec![0.0f32; N_FFT / 2];
    x.push(pcm[0]);
    x.extend(pcm.windows(2).map(|w| w[1] - 0.97 * w[0]));
    x.resize(pcm.len() + N_FFT, 0.0);
    let off = (N_FFT - WIN) / 2; // the window sits centred in the FFT frame
    let window: Vec<f32> = (0..WIN).map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / (WIN - 1) as f64).cos()) as f32).collect();
    let filters = mel_filters();
    let fft = FftPlanner::new().plan_fft_forward(N_FFT);
    let mut out = vec![0.0f32; frames * N_MELS];
    let mut buf = vec![Complex32::default(); N_FFT];
    for f in 0..frames {
        buf.fill(Complex32::default());
        for (n, w) in window.iter().enumerate() {
            buf[off + n].re = x[f * HOP + off + n] * w;
        }
        fft.process(&mut buf);
        let power: Vec<f32> = buf[..=N_FFT / 2].iter().map(|c| c.norm_sqr()).collect();
        for (m, row) in filters.chunks(N_FFT / 2 + 1).enumerate() {
            let e: f32 = row.iter().zip(&power).map(|(a, b)| a * b).sum();
            out[f * N_MELS + m] = (e + 2f32.powi(-24)).ln();
        }
    }
    for m in 0..N_MELS {
        let col = || (0..frames).map(|f| out[f * N_MELS + m]);
        let mean = col().sum::<f32>() / frames as f32;
        let std = (col().map(|v| (v - mean).powi(2)).sum::<f32>() / (frames - 1) as f32).sqrt();
        for f in 0..frames {
            out[f * N_MELS + m] = (out[f * N_MELS + m] - mean) / (std + 1e-5);
        }
    }
    out
}

/// Slaney-scale, Slaney-normalised triangular filters, [N_MELS, N_FFT/2+1].
fn mel_filters() -> Vec<f32> {
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |f: f64| if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + (f / 1000.0).ln() / log_step };
    let to_hz = |m: f64| if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * ((m - 15.0) * log_step).exp() };
    let nyquist = 8000.0;
    let bins = N_FFT / 2 + 1;
    let pts: Vec<f64> = (0..N_MELS + 2).map(|i| to_hz(to_mel(nyquist) * i as f64 / (N_MELS + 1) as f64)).collect();
    let mut out = vec![0.0f32; N_MELS * bins];
    for m in 0..N_MELS {
        for k in 0..bins {
            let f = nyquist * k as f64 / (bins - 1) as f64;
            let down = (f - pts[m]) / (pts[m + 1] - pts[m]);
            let up = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            out[m * bins + k] = (down.min(up).max(0.0) * 2.0 / (pts[m + 2] - pts[m])) as f32;
        }
    }
    out
}

/// 1x1 convolution weights [out, in, 1] as a linear layer.
fn pointwise(vb: VarBuilder, i: usize, o: usize) -> candle_core::Result<Linear> {
    Ok(Linear::new(vb.get((o, i, 1), "weight")?.squeeze(2)?, None))
}

struct FeedForward(Linear, Linear);

impl FeedForward {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self(linear_no_bias(D_MODEL, 4 * D_MODEL, vb.pp("linear1"))?, linear_no_bias(4 * D_MODEL, D_MODEL, vb.pp("linear2"))?))
    }
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.1.forward(&self.0.forward(x)?.silu()?)
    }
}

/// Self-attention with Transformer-XL relative positions.
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    pos: Linear,
    bias_u: Tensor, // [1, heads, 1, head_dim]
    bias_v: Tensor,
}

impl Attention {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let l = |n| linear_no_bias(D_MODEL, D_MODEL, vb.pp(n));
        let bias = |n| vb.get((HEADS, D_MODEL / HEADS), n)?.reshape((1, HEADS, 1, D_MODEL / HEADS));
        Ok(Self { q: l("q_proj")?, k: l("k_proj")?, v: l("v_proj")?, o: l("o_proj")?, pos: l("relative_k_proj")?, bias_u: bias("bias_u")?, bias_v: bias("bias_v")? })
    }

    /// `x` [b, t, d]; `pos` [1, 2t-1, d], relative positions t-1 down to -(t-1).
    fn forward(&self, x: &Tensor, pos: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let hd = D_MODEL / HEADS;
        let heads = |l: &Linear, x: &Tensor| l.forward(x)?.reshape((b, t, HEADS, hd))?.transpose(1, 2);
        let (q, k, v) = (heads(&self.q, x)?, heads(&self.k, x)?, heads(&self.v, x)?.contiguous()?);
        let scale = (hd as f64).powf(-0.5);
        let p = self.pos.forward(pos)?.reshape((1, 2 * t - 1, HEADS, hd))?.permute((0, 2, 3, 1))?.contiguous()?;
        let bd = q.broadcast_add(&self.bias_v)?.contiguous()?.broadcast_matmul(&p)?; // [b, h, t, 2t-1]
        // Row i, key j needs relative position i-j, at column t-1-i+j.
        let bd = bd.pad_with_zeros(D::Minus1, 1, 0)?.reshape((b, HEADS, 2 * t, t))?.narrow(2, 1, 2 * t - 1)?.reshape((b, HEADS, t, 2 * t - 1))?.narrow(3, 0, t)?;
        let ac = q.broadcast_add(&self.bias_u)?.contiguous()?.matmul(&k.t()?.contiguous()?)?;
        let w = ops::softmax_last_dim(&((ac + bd)? * scale)?)?;
        self.o.forward(&w.matmul(&v)?.transpose(1, 2)?.reshape((b, t, D_MODEL))?)
    }
}

struct Convolution {
    pw1: Linear,
    depthwise: Tensor, // [d, 1, 9]
    scale: Tensor,     // batch norm folded: x * scale + shift, [1, d, 1]
    shift: Tensor,
    pw2: Linear,
}

impl Convolution {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let n = vb.pp("norm");
        let g = |k| n.get(D_MODEL, k)?.to_dtype(DType::F32); // fold in f32, then store as the encoder's dtype
        let scale = (g("weight")? / (g("running_var")? + 1e-5)?.sqrt()?)?;
        let shift = (g("bias")? - (g("running_mean")? * &scale)?)?.to_dtype(vb.dtype())?;
        let scale = scale.to_dtype(vb.dtype())?;
        Ok(Self {
            pw1: pointwise(vb.pp("pointwise_conv1"), D_MODEL, 2 * D_MODEL)?,
            depthwise: vb.get((D_MODEL, 1, 9), "depthwise_conv.weight")?,
            scale: scale.reshape((1, D_MODEL, 1))?,
            shift: shift.reshape((1, D_MODEL, 1))?,
            pw2: pointwise(vb.pp("pointwise_conv2"), D_MODEL, D_MODEL)?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.pw1.forward(x)?;
        let h = (h.narrow(D::Minus1, 0, D_MODEL)? * ops::sigmoid(&h.narrow(D::Minus1, D_MODEL, D_MODEL)?)?)?; // GLU
        let h = h.transpose(1, 2)?.contiguous()?.conv1d(&self.depthwise, 4, 1, 1, D_MODEL)?;
        let h = h.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?.silu()?;
        self.pw2.forward(&h.transpose(1, 2)?)
    }
}

struct Block {
    ff1: FeedForward,
    attn: Attention,
    conv: Convolution,
    ff2: FeedForward,
    norms: [LayerNorm; 5], // ff1, attention, conv, ff2, out
}

impl Block {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let n = |k| layer_norm(D_MODEL, 1e-5, vb.pp(k));
        Ok(Self {
            ff1: FeedForward::new(vb.pp("feed_forward1"))?,
            attn: Attention::new(vb.pp("self_attn"))?,
            conv: Convolution::new(vb.pp("conv"))?,
            ff2: FeedForward::new(vb.pp("feed_forward2"))?,
            norms: [n("norm_feed_forward1")?, n("norm_self_att")?, n("norm_conv")?, n("norm_feed_forward2")?, n("norm_out")?],
        })
    }

    fn forward(&self, x: &Tensor, pos: &Tensor) -> candle_core::Result<Tensor> {
        let [n1, n2, n3, n4, n5] = &self.norms;
        let x = (x + (self.ff1.forward(&n1.forward(x)?)? * 0.5)?)?;
        let x = (&x + self.attn.forward(&n2.forward(&x)?, pos)?)?;
        let x = (&x + self.conv.forward(&n3.forward(&x)?)?)?;
        let x = (&x + (self.ff2.forward(&n4.forward(&x)?)? * 0.5)?)?;
        n5.forward(&x)
    }
}

/// Sinusoidal embeddings for relative positions t-1 down to -(t-1), sin/cos interleaved.
fn positions(t: usize, dev: &Device) -> candle_core::Result<Tensor> {
    let mut v = Vec::with_capacity((2 * t - 1) * D_MODEL);
    for p in 0..2 * t - 1 {
        let rel = (t - 1) as f32 - p as f32;
        for i in 0..D_MODEL / 2 {
            let a = rel / 10000f32.powf(2.0 * i as f32 / D_MODEL as f32);
            v.extend([a.sin(), a.cos()]);
        }
    }
    Tensor::from_vec(v, (1, 2 * t - 1, D_MODEL), dev)
}

struct Encoder {
    convs: Vec<(Conv2d, bool)>, // 8x subsampling: three stride-2 stages; bool = ReLU after
    proj: Linear,
    blocks: Vec<Block>,
}

impl Encoder {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let s = vb.pp("subsampling.layers");
        let cfg = |groups| Conv2dConfig { padding: 1, stride: 2, groups, ..Default::default() };
        let pw = |i: usize| conv2d(256, 256, 1, Conv2dConfig::default(), s.pp(i));
        let convs = vec![
            (conv2d(1, 256, 3, cfg(1), s.pp(0))?, true),
            (conv2d(256, 256, 3, cfg(256), s.pp(2))?, false),
            (pw(3)?, true),
            (conv2d(256, 256, 3, cfg(256), s.pp(5))?, false),
            (pw(6)?, true),
        ];
        let blocks = (0..LAYERS).map(|i| Block::new(vb.pp(format!("layers.{i}")))).collect::<candle_core::Result<_>>()?;
        Ok(Self { convs, proj: linear(256 * N_MELS / 8, D_MODEL, vb.pp("subsampling.linear"))?, blocks })
    }

    /// [b, frames, N_MELS] -> [b, steps, D_MODEL]
    fn forward(&self, feats: &Tensor) -> candle_core::Result<Tensor> {
        let mut x = feats.unsqueeze(1)?;
        for (c, relu) in &self.convs {
            x = c.forward(&x)?;
            if *relu {
                x = x.relu()?;
            }
        }
        let (b, c, t, f) = x.dims4()?;
        let mut x = self.proj.forward(&x.transpose(1, 2)?.reshape((b, t, c * f))?)?;
        let pos = positions(t, x.device())?.to_dtype(x.dtype())?;
        for blk in &self.blocks {
            x = blk.forward(&x, &pos)?;
        }
        Ok(x)
    }
}

/// Two-layer LSTM prediction network over emitted tokens.
struct Predictor {
    embed: Embedding,
    w_ih: Vec<Tensor>, // per layer, transposed: [in, 4h]
    w_hh: Vec<Tensor>,
    bias: Vec<Tensor>, // b_ih + b_hh
    proj: Linear,
}

impl Predictor {
    fn new(vb: VarBuilder) -> candle_core::Result<Self> {
        let l = vb.pp("lstm");
        let (mut w_ih, mut w_hh, mut bias) = (vec![], vec![], vec![]);
        for i in 0..2 {
            w_ih.push(l.get((4 * PRED, PRED), &format!("weight_ih_l{i}"))?.t()?.contiguous()?);
            w_hh.push(l.get((4 * PRED, PRED), &format!("weight_hh_l{i}"))?.t()?.contiguous()?);
            bias.push((l.get(4 * PRED, &format!("bias_ih_l{i}"))? + l.get(4 * PRED, &format!("bias_hh_l{i}"))?)?.unsqueeze(0)?);
        }
        Ok(Self { embed: embedding(BLANK as usize + 1, PRED, vb.pp("embedding"))?, w_ih, w_hh, bias, proj: linear(PRED, PRED, vb.pp("decoder_projector"))? })
    }

    /// Feeds one token; updates `state` (h, c per layer, each [1, PRED]); returns [1, PRED].
    fn step(&self, token: u32, state: &mut [(Tensor, Tensor)]) -> candle_core::Result<Tensor> {
        let mut x = self.embed.forward(&Tensor::new(&[token], self.proj.weight().device())?)?;
        for (i, (h, c)) in state.iter_mut().enumerate() {
            let g = x.matmul(&self.w_ih[i])?.add(&h.matmul(&self.w_hh[i])?)?.broadcast_add(&self.bias[i])?;
            let gate = |k: usize| g.narrow(1, k * PRED, PRED);
            *c = ((ops::sigmoid(&gate(1)?)? * &*c)? + (ops::sigmoid(&gate(0)?)? * gate(2)?.tanh()?)?)?;
            *h = (ops::sigmoid(&gate(3)?)? * c.tanh()?)?;
            x = h.clone();
        }
        self.proj.forward(&x)
    }
}

pub struct Parakeet {
    encoder: Encoder,
    enc_proj: Linear,
    predictor: Predictor,
    joint: Linear,
    pieces: Vec<String>, // token id -> text, "" for special tokens
    lid: Option<Linear>, // language ID over the mean encoder output (lid.safetensors, from finetune/)
    dev: Device,
}

impl Parakeet {
    pub fn load(dir: &Path, dev: &Device) -> Result<Self> {
        let weights = dir.join("model.safetensors");
        let load = |dtype| unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], dtype, dev) }.with_context(|| format!("loading {}", weights.display()));
        let vb = load(DType::F32)?;
        // The encoder is nearly all the compute: half precision on a GPU (half the memory, about
        // twice as fast); the CPU has no fast f16 kernels.
        let half = if dev.is_cpu() { DType::F32 } else { DType::F16 };
        Ok(Self {
            encoder: Encoder::new(load(half)?.pp("encoder"))?,
            enc_proj: linear(D_MODEL, PRED, vb.pp("encoder_projector"))?,
            predictor: Predictor::new(vb.pp("decoder"))?,
            joint: linear(PRED, BLANK as usize + 1 + DURATIONS, vb.pp("joint.head"))?,
            pieces: pieces(&dir.join("tokenizer.json"))?,
            lid: match dir.join("lid.safetensors") {
                p if p.exists() => Some(linear(D_MODEL, LANGS.len(), unsafe { VarBuilder::from_mmaped_safetensors(&[p], DType::F32, dev) }?)?),
                _ => None,
            },
            dev: dev.clone(),
        })
    }

    /// 16 kHz mono samples -> encoder output [steps, D_MODEL].
    fn encode(&self, pcm: &[f32]) -> Result<Tensor> {
        self.encode_features(features(pcm, DITHER))
    }

    fn encode_features(&self, f: Vec<f32>) -> Result<Tensor> {
        ensure!(!f.is_empty(), "audio too short");
        let n = f.len() / N_MELS;
        let x = Tensor::from_vec(f, (1, n, N_MELS), &self.dev)?.to_dtype(self.encoder.proj.weight().dtype())?;
        Ok(self.encoder.forward(&x)?.to_dtype(DType::F32)?.squeeze(0)?)
    }

    /// Greedy token-and-duration decoding: (token, encoder step, steps it lasts).
    fn decode(&self, enc: &Tensor) -> Result<Vec<(u32, usize, usize)>> {
        let enc = self.enc_proj.forward(enc)?;
        let t = enc.dim(0)?;
        let zero = Tensor::zeros((1, PRED), DType::F32, &self.dev)?;
        let mut state = vec![(zero.clone(), zero.clone()), (zero.clone(), zero)];
        let mut g = self.predictor.step(BLANK, &mut state)?;
        let (mut out, mut i, mut symbols) = (vec![], 0, 0);
        while i < t {
            let logits: Vec<f32> = self.joint.forward(&enc.narrow(0, i, 1)?.add(&g)?.relu()?)?.squeeze(0)?.to_vec1()?;
            let argmax = |s: &[f32]| s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let (tok, mut dur) = (argmax(&logits[..=BLANK as usize]) as u32, argmax(&logits[BLANK as usize + 1..]));
            if tok != BLANK {
                out.push((tok, i, dur));
                g = self.predictor.step(tok, &mut state)?;
                symbols += 1;
            }
            if dur == 0 && (tok == BLANK || symbols >= MAX_SYMBOLS) {
                dur = 1;
            }
            if dur > 0 {
                symbols = 0;
            }
            i += dur;
        }
        Ok(out)
    }

    /// Groups decoded tokens into words, timed in seconds from the start of the audio, given
    /// that the tokens' segment starts `offset` samples in.
    fn words(&self, toks: &[(u32, usize, usize)], offset: usize, out: &mut Vec<Word>) {
        let sec = |step: usize| offset as f32 / SAMPLE_RATE as f32 + step as f32 * STEP_SECONDS;
        let first = out.len();
        for &(id, step, dur) in toks {
            let piece = &self.pieces[id as usize];
            let end = sec(step + dur.max(1));
            match (piece.strip_prefix('▁'), out[first..].last_mut()) {
                _ if piece.is_empty() => {}
                (None, Some(w)) => {
                    w.text += piece;
                    w.end = end;
                }
                (p, _) => out.push(Word { text: p.unwrap_or(piece).to_string(), start: sec(step), end }),
            }
        }
    }

    /// Text with word times, and (language, probability) when a language-ID head is loaded.
    /// Any length: long audio is cut at pauses (see `segments`).
    pub fn transcribe(&self, pcm: &[f32]) -> Result<Transcript> {
        let (mut words, mut sum, mut steps, mut offset) = (vec![], None::<Tensor>, 0, 0);
        for s in segments(pcm) {
            offset += s.len();
            if s.len() < 2 * HOP {
                continue;
            }
            let enc = self.encode(s)?;
            steps += enc.dim(0)?;
            let total = enc.sum(0)?;
            sum = Some(match sum {
                Some(prev) => (prev + total)?,
                None => total,
            });
            self.words(&self.decode(&enc)?, offset - s.len(), &mut words);
        }
        words.retain(|w| !w.text.is_empty());
        let lang = match (&self.lid, sum) {
            (Some(lid), Some(sum)) => {
                let p: Vec<f32> = ops::softmax_last_dim(&lid.forward(&(sum / steps as f64)?.unsqueeze(0)?)?)?.squeeze(0)?.to_vec1()?;
                let (i, &p) = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
                Some((LANGS[i], p))
            }
            _ => None,
        };
        let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        Ok(Transcript { text, words, language: lang })
    }
}

const STEP_SECONDS: f32 = 8.0 * HOP as f32 / SAMPLE_RATE as f32; // one encoder step, 80 ms

pub struct Word {
    pub text: String,
    pub start: f32, // seconds
    pub end: f32,
}

pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
    pub language: Option<(&'static str, f32)>,
}

impl Transcript {
    /// JSON with times shifted by `offset` seconds.
    pub fn json(&self, offset: f32) -> serde_json::Value {
        let r = |x: f32| ((x + offset) as f64 * 100.0).round() / 100.0;
        let (lang, p) = self.language.unwrap_or(("?", 0.0));
        serde_json::json!({
            "text": self.text,
            "language": lang,
            "language_confidence": (p as f64 * 100.0).round() / 100.0,
            "words": self.words.iter().map(|w| serde_json::json!({"word": w.text, "start": r(w.start), "end": r(w.end)})).collect::<Vec<_>>(),
        })
    }
}

const MAX_SEGMENT: usize = 30 * SAMPLE_RATE;
const MIN_SEGMENT: usize = 20 * SAMPLE_RATE;

/// Splits audio longer than 30 s at the quietest 100 ms between 20 and 30 s into each piece:
/// attention cost grows with the square of the length, and pauses rarely fall inside words.
fn segments(pcm: &[f32]) -> Vec<&[f32]> {
    let (mut out, mut rest) = (vec![], pcm);
    let win = SAMPLE_RATE / 10;
    while rest.len() > MAX_SEGMENT {
        let energy = |s: usize| rest[s..s + win].iter().map(|x| x * x).sum::<f32>();
        let quiet = (MIN_SEGMENT..MAX_SEGMENT - win).step_by(HOP).min_by(|&a, &b| energy(a).total_cmp(&energy(b))).unwrap();
        let (head, tail) = rest.split_at(quiet + win / 2);
        out.push(head);
        rest = tail;
    }
    out.push(rest);
    out
}

/// CER/WER per language over a manifest (audio_path<TAB>lang<TAB>transcript), every `every`-th
/// line. Both sides are lowercased and stripped of punctuation and digits first (the model
/// writes "25" where references spell numbers out, which still counts against it).
pub fn eval(dir: &Path, manifest: &str, every: usize) -> Result<()> {
    let m = Parakeet::load(dir, &crate::train::device())?;
    let mut by_lang: std::collections::BTreeMap<String, [usize; 6]> = Default::default(); // char errs, chars, word errs, words, utts, language right
    let text = std::fs::read_to_string(manifest).with_context(|| format!("reading {manifest}"))?;
    for line in text.lines().step_by(every.max(1)) {
        let mut p = line.splitn(3, '\t');
        let (Some(path), Some(lang), Some(want)) = (p.next(), p.next(), p.next()) else { continue };
        let t = m.transcribe(&crate::audio::load(Path::new(path))?)?;
        let (hyp, want, detected) = (text::normalise(&t.text), text::normalise(want), t.language);
        let e = by_lang.entry(lang.to_string()).or_default();
        e[5] += detected.is_some_and(|(l, _)| l == lang) as usize;
        let (h, w): (Vec<char>, Vec<char>) = (hyp.chars().collect(), want.chars().collect());
        e[0] += text::edit_distance(&h, &w);
        e[1] += w.len();
        let (h, w): (Vec<&str>, Vec<&str>) = (hyp.split(' ').collect(), want.split(' ').collect());
        e[2] += text::edit_distance(&h, &w);
        e[3] += w.len();
        e[4] += 1;
    }
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    for (lang, e) in &by_lang {
        let lid = if m.lid.is_some() { format!(" language {:.2}%", pct(e[5], e[4])) } else { String::new() };
        println!("{lang}: CER {:.2}% WER {:.2}%{lid} ({} utterances)", pct(e[0], e[1]), pct(e[2], e[3]), e[4]);
    }
    Ok(())
}

pub fn transcribe(dir: &Path, files: &[&str], json: bool) -> Result<()> {
    let m = Parakeet::load(dir, &crate::train::device())?;
    for f in files {
        let pcm = crate::audio::load(Path::new(f))?;
        let t0 = std::time::Instant::now();
        let t = m.transcribe(&pcm)?;
        if json {
            let mut j = t.json(0.0);
            j["path"] = (*f).into();
            println!("{j}");
        } else {
            let (lang, p) = t.language.unwrap_or(("?", 0.0));
            println!("{f}\t{lang}\t{p:.2}\t{}", t.text);
        }
        let secs = pcm.len() as f64 / SAMPLE_RATE as f64;
        eprintln!("[{secs:.1} s audio in {:.2} s]", t0.elapsed().as_secs_f64());
    }
    Ok(())
}

const FRAME: usize = SAMPLE_RATE * 3 / 100; // 30 ms
const PAUSE: usize = 20; // frames of quiet (600 ms) that end an utterance
const PRE_ROLL: usize = 10; // quiet frames kept before speech starts
const MIN_VOICED: usize = 5; // shorter blips (clicks, coughs) are dropped

/// Cuts live audio into utterances at pauses. A frame is speech when it is well above the noise
/// floor, which follows the quietest recent frames (instantly down, slowly up). Utterances come
/// with the sample they start at, counted from the start of the stream.
#[derive(Default)]
pub struct Endpointer {
    buf: Vec<f32>,
    partial: Vec<f32>,
    pos: usize, // samples moved from `partial` into frames so far
    floor: f32,
    voiced: usize,
    quiet: usize,
}

impl Endpointer {
    pub fn push(&mut self, pcm: &[f32]) -> Vec<(usize, Vec<f32>)> {
        self.partial.extend_from_slice(pcm);
        let frames: Vec<f32> = self.partial.drain(..self.partial.len() / FRAME * FRAME).collect();
        let mut out = vec![];
        for f in frames.chunks(FRAME) {
            let rms = (f.iter().map(|x| x * x).sum::<f32>() / FRAME as f32).sqrt();
            self.floor = rms.min(self.floor.max(1e-4) * 1.002);
            if rms > 3.0 * self.floor + 2e-3 {
                (self.voiced, self.quiet) = (self.voiced + 1, 0);
            } else {
                self.quiet += 1;
            }
            self.buf.extend_from_slice(f);
            self.pos += FRAME;
            if self.voiced == 0 {
                let excess = self.buf.len().saturating_sub(PRE_ROLL * FRAME);
                self.buf.drain(..excess);
            } else if self.quiet >= PAUSE {
                out.extend(self.take());
            } else if self.buf.len() > MAX_SEGMENT {
                let (start, head) = (self.pos - self.buf.len(), segments(&self.buf)[0].len());
                out.push((start, self.buf.drain(..head).collect()));
            }
        }
        out
    }

    /// The utterance still open, if speech has started: for partial results.
    pub fn pending(&self) -> Option<(usize, &[f32])> {
        (self.voiced >= MIN_VOICED).then(|| (self.pos - self.buf.len(), &self.buf[..]))
    }

    /// End of input: whatever speech is buffered.
    pub fn finish(&mut self) -> Option<(usize, Vec<f32>)> {
        self.pos += self.partial.len();
        self.buf.append(&mut self.partial);
        self.take()
    }

    fn take(&mut self) -> Option<(usize, Vec<f32>)> {
        let voiced = std::mem::take(&mut self.voiced);
        self.quiet = 0;
        let start = self.pos - self.buf.len();
        let u = std::mem::take(&mut self.buf);
        (voiced >= MIN_VOICED).then_some((start, u))
    }
}

/// Little-endian 16-bit PCM to samples, leaving a trailing odd byte in `bytes`.
pub fn s16le(bytes: &mut Vec<u8>) -> Vec<f32> {
    let whole = bytes.len() / 2 * 2;
    let out = bytes[..whole].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
    bytes.drain(..whole);
    out
}

/// Live: 16 kHz mono s16le PCM on stdin; prints `start<TAB>end<TAB>language<TAB>p<TAB>text` per
/// utterance (seconds from the start), as soon as its speaker pauses. Recognition runs on its own
/// thread so input is never held up.
pub fn stream(dir: &Path) -> Result<()> {
    use std::io::Read;
    let m = Parakeet::load(dir, &crate::train::device())?;
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<f32>)>();
    let worker = std::thread::spawn(move || -> Result<()> {
        for (start, u) in rx {
            let t = m.transcribe(&u)?;
            let (lang, p) = t.language.unwrap_or(("?", 0.0));
            let (start, end) = (start as f32 / SAMPLE_RATE as f32, (start + u.len()) as f32 / SAMPLE_RATE as f32);
            if !t.text.is_empty() {
                println!("{start:.2}\t{end:.2}\t{lang}\t{p:.2}\t{}", t.text);
            }
        }
        Ok(())
    });
    let (mut ep, mut stdin) = (Endpointer::default(), std::io::stdin().lock());
    let (mut buf, mut bytes) = (vec![0u8; SAMPLE_RATE / 10 * 2], vec![]); // 100 ms reads
    loop {
        let n = stdin.read(&mut buf)?;
        bytes.extend_from_slice(&buf[..n]);
        let mut utts = ep.push(&s16le(&mut bytes));
        if n == 0 {
            utts.extend(ep.finish());
        }
        for u in utts {
            if tx.send(u).is_err() {
                break; // worker failed; its error is reported below
            }
        }
        if n == 0 {
            drop(tx);
            return worker.join().expect("recognition thread panicked");
        }
    }
}

/// Token pieces from a Hugging Face tokenizer.json; added (special) tokens map to "".
fn pieces(path: &Path) -> Result<Vec<String>> {
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?;
    let vocab = j["model"]["vocab"].as_object().context("tokenizer.json: no model.vocab")?;
    let mut out = vec![String::new(); BLANK as usize + 1];
    for (piece, id) in vocab {
        out[id.as_u64().context("bad id")? as usize] = piece.clone();
    }
    for t in j["added_tokens"].as_array().into_iter().flatten() {
        if let Some(id) = t["id"].as_u64() {
            out[id as usize].clear();
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpointer_cuts_at_pauses() {
        let sec = |s: f32| (s * SAMPLE_RATE as f32) as usize;
        let quiet = |s| (0..sec(s)).map(|i| (i as f32 * 12.9898).sin() * 1e-3).collect::<Vec<_>>();
        let tone = |s| (0..sec(s)).map(|i| (i as f32 * 0.1).sin() * 0.3).collect::<Vec<_>>();
        let click = tone(0.06);
        let audio = [quiet(1.0), tone(1.0), quiet(1.0), click, quiet(1.0), tone(1.5), quiet(0.2)].concat();
        let mut ep = Endpointer::default();
        // Fed in uneven pieces, as stdin delivers it.
        let utts: Vec<_> = audio.chunks(1234).flat_map(|c| ep.push(c)).collect();
        assert_eq!(utts.len(), 1, "the click is dropped and the last utterance is still open");
        let len = utts[0].1.len() as f32 / SAMPLE_RATE as f32;
        assert!((1.85..2.0).contains(&len), "pre-roll + tone + pause, got {len} s");
        assert!(utts[0].0.abs_diff(sec(0.7)) <= FRAME, "starts 300 ms before the tone: {}", utts[0].0);
        assert!(ep.pending().is_some_and(|(start, _)| start.abs_diff(sec(3.76)) <= FRAME));
        let (start, last) = ep.finish().expect("final utterance");
        assert!(last.len() >= sec(1.5) && last.len() < sec(2.1));
        assert_eq!(start + last.len(), audio.len(), "times line up with the input");
        assert!(ep.finish().is_none());
    }

    /// Compares with dumps from the transformers implementation: `<stem>.wav` (16 kHz mono),
    /// `<stem>.feat` (features) and `<stem>.enc` (encoder output), little-endian f32.
    #[test]
    #[ignore = "needs PARAKEET_DIR (weights) and PARAKEET_REF (reference dump stem)"]
    fn matches_reference() -> Result<()> {
        let (dir, stem) = (std::env::var("PARAKEET_DIR")?, std::env::var("PARAKEET_REF")?);
        let read = |ext: &str| -> Result<Vec<f32>> { Ok(std::fs::read(format!("{stem}.{ext}"))?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()) };
        let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let pcm = crate::audio::load(Path::new(&format!("{stem}.wav")))?;
        let (f, want) = (features(&pcm, 0.0), read("feat")?);
        assert_eq!(f.len(), want.len());
        let d = max_diff(&f, &want);
        assert!(d < 1e-2, "features differ by {d}");
        let m = Parakeet::load(Path::new(&dir), &Device::Cpu)?;
        let enc = m.encode_features(f)?;
        let (got, want) = (enc.flatten_all()?.to_vec1::<f32>()?, read("enc")?);
        assert_eq!(got.len(), want.len());
        let d = max_diff(&got, &want);
        assert!(d < 5e-2, "encoder output differs by {d}");
        // Long audio is cut into pieces of at most 30 s that cover it exactly.
        let long: Vec<f32> = pcm.iter().cycle().take(75 * SAMPLE_RATE).copied().collect();
        let segs = segments(&long);
        assert!(segs.len() == 3 && segs.iter().all(|s| s.len() <= MAX_SEGMENT) && segs.iter().map(|s| s.len()).sum::<usize>() == long.len());
        println!("features ok, encoder max diff {d}: {}", m.transcribe(&pcm)?.text);
        Ok(())
    }
}
