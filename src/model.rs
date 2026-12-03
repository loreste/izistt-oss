//! Streaming Conformer-CTC encoder (~18M params) with a language-ID head. Built only from
//! basic candle ops so it trains on CPU, Metal and CUDA alike.
//!
//! Streaming: attention sees its own chunk plus LEFT_CHUNKS earlier chunks, and the
//! depthwise conv is causal. Training uses the same mask, so a stream fed chunk by chunk
//! (with per-layer caches) gives exactly the batch result.
use crate::{audio::N_MELS, text};
use candle_core::{D, Module, Result, Tensor};
use candle_nn::{Init, Linear, VarBuilder, linear};

pub const SUBSAMPLE: usize = 4; // stack 4 frames -> 40 ms per output step
const DIM: usize = 256;
const HEADS: usize = 4;
const LAYERS: usize = 12;
const FF: usize = 1024;
const KERNEL: usize = 15;
const DROPOUT: f32 = 0.1;
pub const CHUNK: usize = 8; // output steps per chunk: 320 ms latency
const LEFT_CHUNKS: usize = 16; // ~5 s of left context per layer

fn dropout(x: Tensor, train: bool) -> Result<Tensor> {
    if train { candle_nn::ops::dropout(&x, DROPOUT) } else { Ok(x) }
}
fn softmax(x: &Tensor) -> Result<Tensor> {
    let e = x.broadcast_sub(&x.max_keepdim(D::Minus1)?.detach())?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

struct Norm(Tensor, Tensor);
impl Norm {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self(vb.get_with_hints(DIM, "weight", Init::Const(1.))?, vb.get_with_hints(DIM, "bias", Init::Const(0.))?))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let xc = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let std = (xc.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?;
        xc.broadcast_div(&std)?.broadcast_mul(&self.0)?.broadcast_add(&self.1)
    }
}

struct FeedForward {
    norm: Norm,
    up: Linear,
    down: Linear,
}
impl FeedForward {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self { norm: Norm::new(vb.pp("norm"))?, up: linear(DIM, FF, vb.pp("up"))?, down: linear(FF, DIM, vb.pp("down"))? })
    }
    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let h = dropout(self.up.forward(&self.norm.forward(x)?)?.silu()?, train)?;
        dropout(self.down.forward(&h)?, train)
    }
}

struct Attention {
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}
impl Attention {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm: Norm::new(vb.pp("norm"))?,
            q: linear(DIM, DIM, vb.pp("q"))?,
            k: linear(DIM, DIM, vb.pp("k"))?,
            v: linear(DIM, DIM, vb.pp("v"))?,
            out: linear(DIM, DIM, vb.pp("out"))?,
        })
    }
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>, cache: Option<&mut LayerCache>, train: bool) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let dh = DIM / HEADS;
        // Separate projections: slicing one fused qkv makes backward zero-fill full-size buffers.
        let x = self.norm.forward(x)?;
        let heads = |l: &Linear| l.forward(&x)?.reshape((b, t, HEADS, dh))?.transpose(1, 2)?.contiguous();
        let (q, mut k, mut v) = (heads(&self.q)?, heads(&self.k)?, heads(&self.v)?);
        if let Some(c) = cache {
            if let Some((pk, pv)) = c.kv.take() {
                (k, v) = (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?);
            }
            let n = k.dim(2)?;
            let keep = n.min(LEFT_CHUNKS * CHUNK);
            c.kv = Some((k.narrow(2, n - keep, keep)?, v.narrow(2, n - keep, keep)?));
        }
        let mut att = (q.matmul(&k.t()?.contiguous()?)? / (dh as f64).sqrt())?;
        if let Some(m) = mask {
            att = att.broadcast_add(m)?;
        }
        let att = dropout(softmax(&att)?, train)?;
        let y = att.matmul(&v.contiguous()?)?.transpose(1, 2)?.contiguous()?.reshape((b, t, DIM))?;
        dropout(self.out.forward(&y)?, train)
    }
}

struct Conv {
    norm: Norm,
    glu_a: Linear,
    glu_b: Linear,
    depthwise: Tensor, // [KERNEL, DIM]
    dw_norm: Norm,
    pw_out: Linear,
}
impl Conv {
    fn new(vb: VarBuilder) -> Result<Self> {
        let std = (1.0 / KERNEL as f64).sqrt();
        Ok(Self {
            norm: Norm::new(vb.pp("norm"))?,
            glu_a: linear(DIM, DIM, vb.pp("glu_a"))?,
            glu_b: linear(DIM, DIM, vb.pp("glu_b"))?,
            depthwise: vb.get_with_hints((KERNEL, DIM), "depthwise", Init::Randn { mean: 0., stdev: std })?,
            dw_norm: Norm::new(vb.pp("dw_norm"))?,
            pw_out: linear(DIM, DIM, vb.pp("pw_out"))?,
        })
    }
    fn forward(&self, x: &Tensor, time: Option<&Tensor>, cache: Option<&mut LayerCache>, train: bool) -> Result<Tensor> {
        let x = self.norm.forward(x)?;
        let mut h = (self.glu_a.forward(&x)? * candle_nn::ops::sigmoid(&self.glu_b.forward(&x)?)?)?; // GLU
        if let Some(tm) = time {
            h = h.broadcast_mul(tm)?; // zero padding so it can't leak into real frames
        }
        // Causal depthwise conv as a sum of shifted slices over [left context | h]. candle's
        // grouped conv1d backward ignores groups; an index_select gather benchmarked ~2x slower.
        let (b, t, _) = h.dims3()?;
        let left = match cache.as_ref().and_then(|c| c.conv.clone()) {
            Some(l) => l,
            None => Tensor::zeros((b, KERNEL - 1, DIM), h.dtype(), h.device())?,
        };
        let p = Tensor::cat(&[&left, &h], 1)?;
        if let Some(c) = cache {
            c.conv = Some(p.narrow(1, t, KERNEL - 1)?.contiguous()?);
        }
        let mut acc = p.narrow(1, 0, t)?.broadcast_mul(&self.depthwise.get(0)?)?;
        for j in 1..KERNEL {
            acc = (acc + p.narrow(1, j, t)?.broadcast_mul(&self.depthwise.get(j)?)?)?;
        }
        dropout(self.pw_out.forward(&self.dw_norm.forward(&acc)?.silu()?)?, train)
    }
}

struct Block {
    ff1: FeedForward,
    att: Attention,
    conv: Conv,
    ff2: FeedForward,
}
impl Block {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ff1: FeedForward::new(vb.pp("ff1"))?,
            att: Attention::new(vb.pp("att"))?,
            conv: Conv::new(vb.pp("conv"))?,
            ff2: FeedForward::new(vb.pp("ff2"))?,
        })
    }
    fn forward(&self, x: &Tensor, m: &Masks, mut cache: Option<&mut LayerCache>, train: bool) -> Result<Tensor> {
        let x = (x + (self.ff1.forward(x, train)? * 0.5)?)?;
        let x = (&x + self.att.forward(&x, m.key.as_ref(), cache.as_deref_mut(), train)?)?;
        let x = (&x + self.conv.forward(&x, m.time.as_ref(), cache, train)?)?;
        // Pre-norm only: each sub-layer normalises its input and the residual path stays
        // untouched. A LayerNorm on every block output trained several times slower.
        &x + (self.ff2.forward(&x, train)? * 0.5)?
    }
}

/// Batch-mode masks; both are `None` when streaming one chunk at a time.
struct Masks {
    key: Option<Tensor>,  // [B,1,T,T] additive: chunk/left-context window and padding
    time: Option<Tensor>, // [B,T,1] 1 on real steps, 0 on padding
}

/// Per-layer streaming state: attention keys/values of the left context, conv tail.
#[derive(Default)]
pub struct LayerCache {
    kv: Option<(Tensor, Tensor)>,
    conv: Option<Tensor>,
}

pub struct Model {
    input: Linear,
    blocks: Vec<Block>,
    norm: Norm, // after the last block
    head: Linear,
    lang: Linear,
}

pub fn out_len(frames: usize) -> usize {
    frames.div_ceil(SUBSAMPLE)
}

impl Model {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            input: linear(N_MELS * SUBSAMPLE, DIM, vb.pp("input"))?,
            blocks: (0..LAYERS).map(|i| Block::new(vb.pp(format!("block{i}")))).collect::<Result<_>>()?,
            norm: Norm::new(vb.pp("norm"))?,
            head: linear(DIM, text::vocab_size(), vb.pp("head"))?,
            lang: linear(DIM, text::LANGS.len(), vb.pp("lang"))?,
        })
    }

    pub fn new_cache() -> Vec<LayerCache> {
        (0..LAYERS).map(|_| LayerCache::default()).collect()
    }

    fn encode(&self, feats: &Tensor, m: &Masks, mut caches: Option<&mut [LayerCache]>, train: bool) -> Result<Tensor> {
        let (b, t, _) = feats.dims3()?;
        let t = t / SUBSAMPLE;
        let mut x = dropout(self.input.forward(&feats.reshape((b, t, N_MELS * SUBSAMPLE))?)?, train)?;
        for (i, blk) in self.blocks.iter().enumerate() {
            x = blk.forward(&x, m, caches.as_mut().map(|c| &mut c[i]), train)?;
        }
        self.norm.forward(&x)
    }

    /// Batch mode. feats [B, T, N_MELS] (T a multiple of SUBSAMPLE), `lens` = valid frames.
    /// Returns (CTC logits [B, T/SUBSAMPLE, vocab], language logits [B, LANGS]).
    pub fn forward(&self, feats: &Tensor, lens: &[usize], train: bool) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = feats.dims3()?;
        let t = t / SUBSAMPLE;
        let dev = feats.device();
        let lens: Vec<usize> = lens.iter().map(|&l| out_len(l)).collect();
        let chunk = |i: usize| i / CHUNK;
        let key: Vec<f32> = lens
            .iter()
            .flat_map(|&l| {
                (0..t).flat_map(move |i| {
                    (0..t).map(move |j| {
                        let visible = j < l && chunk(j) <= chunk(i) && chunk(j) + LEFT_CHUNKS >= chunk(i);
                        if visible { 0. } else { -1e9 }
                    })
                })
            })
            .collect();
        let time = Tensor::from_vec(lens.iter().flat_map(|&l| (0..t).map(move |i| (i < l) as u8 as f32)).collect(), (b, t, 1), dev)?;
        let m = Masks { key: Some(Tensor::from_vec(key, (b, 1, t, t), dev)?), time: Some(time.clone()) };
        let x = self.encode(feats, &m, None, train)?;
        let counts = Tensor::from_vec(lens.iter().map(|&l| l.max(1) as f32).collect(), (b, 1), dev)?;
        let pooled = x.broadcast_mul(&time)?.sum(1)?.broadcast_div(&counts)?;
        Ok((self.head.forward(&x)?, self.language(&pooled)?))
    }

    /// Streaming mode: one chunk [1, frames <= CHUNK*SUBSAMPLE, N_MELS], frames a multiple of
    /// SUBSAMPLE. Returns (CTC logits [1, steps, vocab], encoder output summed over steps [1, DIM]).
    pub fn forward_chunk(&self, feats: &Tensor, caches: &mut [LayerCache]) -> Result<(Tensor, Tensor)> {
        let x = self.encode(feats, &Masks { key: None, time: None }, Some(caches), false)?;
        Ok((self.head.forward(&x)?, x.sum(1)?))
    }

    /// Language logits from the mean encoder output [N, DIM].
    pub fn language(&self, pooled: &Tensor) -> Result<Tensor> {
        self.lang.forward(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    #[test]
    fn streaming_matches_batch() -> Result<()> {
        let dev = Device::Cpu;
        let model = Model::new(VarBuilder::from_varmap(&VarMap::new(), candle_core::DType::F32, &dev))?;
        // Long enough to roll the left-context cache, ending in a partial chunk.
        let frames = (LEFT_CHUNKS + 3) * CHUNK * SUBSAMPLE + 2 * SUBSAMPLE;
        let x = Tensor::randn(0f32, 1., (1, frames, N_MELS), &dev)?;
        let (batch, batch_lang) = model.forward(&x, &[frames], false)?;

        let mut cache = Model::new_cache();
        let (mut logits, mut sum) = (vec![], None::<Tensor>);
        for start in (0..frames).step_by(CHUNK * SUBSAMPLE) {
            let n = (CHUNK * SUBSAMPLE).min(frames - start);
            let (l, s) = model.forward_chunk(&x.narrow(1, start, n)?, &mut cache)?;
            logits.push(l);
            sum = Some(match sum { Some(p) => (p + s)?, None => s });
        }
        let stream = Tensor::cat(&logits, 1)?;
        let stream_lang = model.language(&(sum.unwrap() / out_len(frames) as f64)?)?;
        let diff = |a: &Tensor, b: &Tensor| -> Result<f32> { (a - b)?.abs()?.max_all()?.to_scalar::<f32>() };
        assert!(diff(&batch, &stream)? < 1e-3, "logits differ by {}", diff(&batch, &stream)?);
        assert!(diff(&batch_lang, &stream_lang)? < 1e-3);
        Ok(())
    }
}
