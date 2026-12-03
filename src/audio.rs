//! Audio decoding and streaming log-mel feature extraction.
use anyhow::{Context, Result, ensure};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{f32::consts::PI, path::Path, process::Command, sync::Arc};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_MELS: usize = 80;
const N_FFT: usize = 512;
const WIN: usize = 400; // 25 ms
const HOP: usize = 160; // 10 ms -> 100 frames/s
const NORM_WINDOW: usize = 300; // causal running mean over ~3 s
const NORM_SCALE: f32 = 4.0; // rough std of log-mel energies

/// Decode anything ffmpeg understands (wav, flac, opus, mp3, ...) to 16 kHz mono f32.
pub fn load(path: &Path) -> Result<Vec<f32>> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-ac", "1", "-ar", &SAMPLE_RATE.to_string(), "-f", "f32le", "-"])
        .output()
        .context("running ffmpeg (is it installed?)")?;
    ensure!(
        out.status.success(),
        "ffmpeg failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr).trim()
    );
    Ok(out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Incremental feature extractor. Normalisation is causal (running mean), so features
/// computed in one go or fed piece by piece are identical: training matches streaming.
pub struct Features {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    filters: Vec<Vec<f32>>, // [N_MELS][N_FFT/2+1]
    pcm: Vec<f32>,          // samples not yet consumed by a frame
    mean: Vec<f32>,
    frames: usize,
}

impl Features {
    pub fn new() -> Self {
        let to_mel = |f: f32| 2595.0 * (1.0 + f / 700.0).log10();
        let to_hz = |m: f32| 700.0 * (10f32.powf(m / 2595.0) - 1.0);
        let top = to_mel(SAMPLE_RATE as f32 / 2.0);
        let pts: Vec<f32> = (0..N_MELS + 2).map(|i| to_hz(top * i as f32 / (N_MELS + 1) as f32)).collect();
        let filters = (0..N_MELS)
            .map(|m| {
                (0..=N_FFT / 2)
                    .map(|b| {
                        let f = (b * SAMPLE_RATE) as f32 / N_FFT as f32;
                        let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
                        ((f - lo) / (c - lo)).min((hi - f) / (hi - c)).max(0.0)
                    })
                    .collect()
            })
            .collect();
        let window = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / WIN as f32).cos()).collect();
        Self { fft: FftPlanner::new().plan_fft_forward(N_FFT), window, filters, pcm: vec![], mean: vec![0.0; N_MELS], frames: 0 }
    }

    /// Feed samples; appends each newly complete frame to `out` (row-major [n, N_MELS]).
    pub fn push(&mut self, pcm: &[f32], out: &mut Vec<f32>) {
        self.pcm.extend_from_slice(pcm);
        let mut buf = vec![Complex32::default(); N_FFT];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        let mut power = vec![0f32; N_FFT / 2 + 1];
        let mut start = 0;
        while start + WIN <= self.pcm.len() {
            let frame = &self.pcm[start..start + WIN];
            for (i, c) in buf.iter_mut().enumerate() {
                *c = Complex32::new(if i < WIN { frame[i] * self.window[i] } else { 0.0 }, 0.0);
            }
            self.fft.process_with_scratch(&mut buf, &mut scratch);
            power.iter_mut().zip(&buf).for_each(|(p, c)| *p = c.norm_sqr());
            self.frames += 1;
            let a = 1.0 / self.frames.min(NORM_WINDOW) as f32;
            for (w, mean) in self.filters.iter().zip(self.mean.iter_mut()) {
                let x = w.iter().zip(&power).map(|(a, b)| a * b).sum::<f32>().max(1e-10).ln();
                *mean += a * (x - *mean);
                out.push((x - *mean) / NORM_SCALE);
            }
            start += HOP;
        }
        self.pcm.drain(..start);
    }
}

/// Whole-clip features, row-major [frames, N_MELS].
pub fn features(pcm: &[f32]) -> Vec<f32> {
    let mut out = vec![];
    Features::new().push(pcm, &mut out);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn streaming_features_match_one_shot() {
        let pcm: Vec<f32> = (0..16_000).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.1).collect();
        let whole = super::features(&pcm);
        let mut f = super::Features::new();
        let mut parts = vec![];
        for piece in pcm.chunks(1234) {
            f.push(piece, &mut parts);
        }
        assert_eq!(whole, parts);
        assert_eq!(whole.len() / super::N_MELS, 1 + (16_000 - 400) / 160);
    }
}
