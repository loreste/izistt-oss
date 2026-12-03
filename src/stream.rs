//! Real-time streaming recognition: audio in, text and language out, 320 ms per chunk.
use crate::{
    audio::{Features, N_MELS},
    model::{CHUNK, LayerCache, Model, SUBSAMPLE},
    text::{CtcDecoder, LANGS},
};
use candle_core::{D, Device, Result, Tensor};

const CHUNK_FRAMES: usize = CHUNK * SUBSAMPLE;

pub struct Stream<'m> {
    model: &'m Model,
    dev: Device,
    features: Features,
    frames: Vec<f32>, // features not yet in a full chunk
    cache: Vec<LayerCache>,
    pooled: Option<Tensor>, // sum of encoder outputs, for language ID
    steps: usize,
    decoder: CtcDecoder,
    pub logits: Vec<f32>, // every step so far [steps, vocab], for beam search at the end
}

impl<'m> Stream<'m> {
    pub fn new(model: &'m Model, dev: &Device) -> Self {
        Self {
            model,
            dev: dev.clone(),
            features: Features::new(),
            frames: vec![],
            cache: Model::new_cache(),
            pooled: None,
            steps: 0,
            decoder: CtcDecoder::default(),
            logits: vec![],
        }
    }

    /// Feed 16 kHz mono samples (any amount). Returns newly recognised text.
    pub fn push(&mut self, pcm: &[f32]) -> Result<String> {
        self.features.push(pcm, &mut self.frames);
        let mut out = String::new();
        while self.frames.len() >= CHUNK_FRAMES * N_MELS {
            let chunk: Vec<f32> = self.frames.drain(..CHUNK_FRAMES * N_MELS).collect();
            out += &self.run(chunk)?;
        }
        Ok(out)
    }

    /// End of audio: decode the final partial chunk.
    pub fn finish(&mut self) -> Result<String> {
        let mut chunk = std::mem::take(&mut self.frames);
        if chunk.is_empty() {
            return Ok(String::new());
        }
        // Zero-pad to whole stacked steps, as training batches are padded.
        chunk.resize((chunk.len() / N_MELS).div_ceil(SUBSAMPLE) * SUBSAMPLE * N_MELS, 0.0);
        self.run(chunk)
    }

    fn run(&mut self, chunk: Vec<f32>) -> Result<String> {
        let n = chunk.len() / N_MELS;
        let (logits, sum) = self.model.forward_chunk(&Tensor::from_vec(chunk, (1, n, N_MELS), &self.dev)?, &mut self.cache)?;
        self.pooled = Some(match self.pooled.take() {
            Some(p) => (p + sum)?,
            None => sum,
        });
        self.steps += n / SUBSAMPLE;
        self.logits.extend(logits.flatten_all()?.to_vec1::<f32>()?);
        Ok(self.decoder.push(&logits.argmax(D::Minus1)?.squeeze(0)?.to_vec1()?))
    }

    /// Most likely language so far and its probability.
    pub fn language(&self) -> Result<Option<(&'static str, f32)>> {
        let Some(p) = &self.pooled else { return Ok(None) };
        let logits: Vec<f32> = self.model.language(&(p / self.steps as f64)?)?.squeeze(0)?.to_vec1()?;
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = logits.iter().map(|l| (l - max).exp()).sum();
        let (i, l) = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("non-empty");
        Ok(Some((LANGS[i], (l - max).exp() / z)))
    }

    pub fn text(&self) -> &str {
        self.decoder.text.trim_end()
    }
}
