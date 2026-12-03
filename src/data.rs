//! Feature cache (`<prefix>.bin` f16 log-mels + `<prefix>.tsv` index), batching, SpecAugment.
use crate::{
    audio::{self, N_MELS},
    model::SUBSAMPLE,
    text,
};
use anyhow::{Context, Result, bail};
use half::f16;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    os::unix::fs::FileExt,
    path::Path,
    sync::{atomic::AtomicUsize, atomic::Ordering, mpsc},
    thread,
};

/// Longest utterance used for training (25 s).
pub const MAX_FRAMES: usize = 2500;
/// Pad lengths to a multiple of this (itself a multiple of SUBSAMPLE). Few distinct tensor
/// shapes keep the GPU buffer pool from growing a new set of buffers for every batch.
const BUCKET: usize = 128;
const _: () = assert!(BUCKET.is_multiple_of(SUBSAMPLE));

/// xorshift64: good enough for shuffling and masking, no extra crate.
pub struct Rng(pub u64);
impl Rng {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// Padded batch, features row-major [len, frames, N_MELS] with `frames` a multiple of BUCKET.
pub struct Batch {
    pub feats: Vec<f32>,
    pub frames: usize,
    pub lens: Vec<usize>,
    pub texts: Vec<String>,
    pub targets: Vec<Vec<u32>>,
    pub langs: Vec<u32>,
}

impl Batch {
    pub fn new(items: Vec<Vec<f32>>, texts: Vec<String>, langs: Vec<u32>) -> Self {
        let lens: Vec<usize> = items.iter().map(|f| f.len() / N_MELS).collect();
        let frames = lens.iter().copied().max().unwrap_or(0).div_ceil(BUCKET).max(1) * BUCKET;
        let mut feats = vec![0.0; items.len() * frames * N_MELS];
        for (i, f) in items.iter().enumerate() {
            feats[i * frames * N_MELS..][..f.len()].copy_from_slice(f);
        }
        let targets = texts.iter().map(|t| text::encode(t)).collect();
        Self { feats, frames, lens, texts, targets, langs }
    }
}

struct Utt {
    offset: u64, // in f16 elements
    frames: usize,
    lang: u32,
    text: String,
}

pub struct Corpus {
    file: File,
    utts: Vec<Utt>,
}

impl Corpus {
    pub fn open(prefix: &str) -> Result<Self> {
        let index = fs::read_to_string(format!("{prefix}.tsv")).with_context(|| format!("reading {prefix}.tsv"))?;
        let utts = index
            .lines()
            .map(|l| {
                let mut p = l.splitn(4, '\t');
                let mut num = || p.next().context("bad index line")?.parse::<u64>().context("bad index number (re-run prep?)");
                let (offset, frames, lang) = (num()?, num()? as usize, num()? as u32);
                Ok(Utt { offset, frames, lang, text: p.next().unwrap_or_default().to_string() })
            })
            .collect::<Result<_>>()?;
        Ok(Self { file: File::open(format!("{prefix}.bin"))?, utts })
    }

    fn features(&self, i: usize) -> Result<Vec<f32>> {
        let u = &self.utts[i];
        let mut raw = vec![0u8; u.frames * N_MELS * 2];
        self.file.read_exact_at(&mut raw, u.offset * 2)?;
        Ok(raw.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect())
    }

    /// Length-sorted batches of at most `max_frames` padded frames. Skips utterances
    /// that are too long or whose transcript can't fit in the subsampled frames.
    pub fn batches(&self, max_frames: usize) -> Vec<Vec<usize>> {
        let fits = |u: &Utt| {
            let l = text::encode(&u.text);
            let repeats = l.windows(2).filter(|w| w[0] == w[1]).count();
            u.frames <= MAX_FRAMES && !l.is_empty() && u.frames.div_ceil(SUBSAMPLE) >= l.len() + repeats
        };
        let mut idx: Vec<usize> = (0..self.utts.len()).filter(|&i| fits(&self.utts[i])).collect();
        idx.sort_by_key(|&i| self.utts[i].frames);
        let mut out: Vec<Vec<usize>> = vec![];
        let bucket = |i: usize| self.utts[i].frames.div_ceil(BUCKET) * BUCKET;
        for i in idx {
            match out.last_mut() {
                Some(b) if bucket(b[0]) == bucket(i) && (b.len() + 1) * bucket(i) <= max_frames => b.push(i),
                _ => out.push(vec![i]),
            }
        }
        out
    }

    pub fn batch(&self, ids: &[usize], mut augment: Option<&mut Rng>) -> Result<Batch> {
        let mut items = Vec::with_capacity(ids.len());
        for &i in ids {
            let mut f = self.features(i)?;
            if let Some(rng) = augment.as_deref_mut() {
                spec_augment(&mut f, rng);
            }
            items.push(f);
        }
        let texts = ids.iter().map(|&i| self.utts[i].text.clone()).collect();
        Ok(Batch::new(items, texts, ids.iter().map(|&i| self.utts[i].lang).collect()))
    }
}

/// 2 frequency masks (<=27 bins) and up to 10 time masks (<=5% of length each). 0 = feature mean.
fn spec_augment(f: &mut [f32], rng: &mut Rng) {
    let t = f.len() / N_MELS;
    for _ in 0..2 {
        let w = rng.below(28);
        let f0 = rng.below(N_MELS - w + 1);
        (0..t).for_each(|i| f[i * N_MELS + f0..][..w].fill(0.0));
    }
    for _ in 0..(t / 100).clamp(1, 10) {
        let w = rng.below(t / 20 + 1);
        let t0 = rng.below(t - w + 1);
        f[t0 * N_MELS..(t0 + w) * N_MELS].fill(0.0);
    }
}

/// Decode + featurise every `audio_path<TAB>lang<TAB>transcript` line of `manifest` in parallel.
pub fn prep(manifest: &Path, prefix: &str) -> Result<()> {
    let mut items: Vec<(String, u32, String)> = vec![];
    for (n, line) in fs::read_to_string(manifest)?.lines().enumerate() {
        let mut p = line.splitn(3, '\t');
        let (Some(path), Some(lang), Some(raw)) = (p.next(), p.next(), p.next()) else {
            bail!("{}:{}: expected audio_path<TAB>lang<TAB>transcript", manifest.display(), n + 1)
        };
        let lang = text::lang_id(lang).with_context(|| format!("{}:{}: unknown language {lang:?}", manifest.display(), n + 1))?;
        // Digits can't be spelled out reliably ("1990" -> "nineteen ninety"), so drop those utterances.
        let t = text::normalise(raw);
        if !t.is_empty() && !raw.chars().any(|c| c.is_ascii_digit()) {
            items.push((path.to_string(), lang, t));
        }
    }
    let next = AtomicUsize::new(0);
    let (tx, rx) = mpsc::sync_channel(256);
    let mut bin = BufWriter::new(File::create(format!("{prefix}.bin"))?);
    let mut tsv = BufWriter::new(File::create(format!("{prefix}.tsv"))?);
    thread::scope(|s| -> Result<()> {
        for _ in 0..thread::available_parallelism().map_or(4, |n| n.get()) {
            let (tx, next, items) = (tx.clone(), &next, &items);
            s.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((path, ..)) = items.get(i) else { break };
                    if tx.send((i, audio::load(Path::new(path)).map(|pcm| audio::features(&pcm)))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let (mut offset, mut skipped) = (0u64, 0usize);
        for (done, (i, feats)) in rx.iter().enumerate() {
            match feats {
                Ok(f) if !f.is_empty() => {
                    for v in &f {
                        bin.write_all(&f16::from_f32(*v).to_le_bytes())?;
                    }
                    writeln!(tsv, "{offset}\t{}\t{}\t{}", f.len() / N_MELS, items[i].1, items[i].2)?;
                    offset += f.len() as u64;
                }
                Ok(_) => skipped += 1,
                Err(e) => {
                    eprintln!("skip: {e:#}");
                    skipped += 1;
                }
            }
            if done % 1000 == 999 {
                eprintln!("{}/{} ({skipped} skipped)", done + 1, items.len());
            }
        }
        eprintln!("done: {} utterances, {skipped} skipped", items.len() - skipped);
        Ok(())
    })?;
    bin.flush()?;
    tsv.flush()?;
    Ok(())
}
