//! Character n-gram language models (interpolated Witten-Bell), one per language, built from
//! training transcripts, and CTC prefix beam search that uses them. Without `lm.<lang>.bin`
//! files in the model directory, decoding is greedy.
use crate::text::{self, LANGS};
use anyhow::{Context, Result};
use std::{collections::HashMap, fs, path::Path};

const ORDER: usize = 6; // characters per n-gram, including the predicted one
const SPACE: u32 = 1; // text::encode(" "); also marks the start of an utterance
const BEAM: usize = 16;
const PRUNE: f32 = -10.0; // skip characters less likely than this (log-prob) in a frame
const NEG: f32 = f32::NEG_INFINITY;

/// Ids are 1..=52, so 6 bits each; leading zeros never occur, so the packing is unique.
fn pack(ids: &[u32]) -> u64 {
    ids.iter().fold(0, |k, &c| k << 6 | c as u64)
}

pub struct Lm {
    ngrams: HashMap<u64, u32>,     // history + char -> count
    ctx: HashMap<u64, (u32, u32)>, // history -> (count, distinct next chars)
}

impl Lm {
    fn new(ngrams: HashMap<u64, u32>) -> Self {
        let mut ctx: HashMap<u64, (u32, u32)> = HashMap::new();
        for (&k, &n) in &ngrams {
            let e = ctx.entry(k >> 6).or_default();
            *e = (e.0 + n, e.1 + 1);
        }
        Self { ngrams, ctx }
    }

    /// ln P(c | hist); `hist` starts with SPACE.
    fn logprob(&self, hist: &[u32], c: u32) -> f32 {
        let mut p = 1.0 / (text::vocab_size() - 1) as f64;
        for s in (hist.len().saturating_sub(ORDER - 1)..=hist.len()).rev() {
            let h = pack(&hist[s..]);
            let Some(&(total, distinct)) = self.ctx.get(&h) else { break };
            let n = self.ngrams.get(&(h << 6 | c as u64)).copied().unwrap_or(0);
            p = (n as f64 + distinct as f64 * p) / (total + distinct) as f64;
        }
        p.ln() as f32
    }
}

fn count<'a>(texts: impl Iterator<Item = &'a str>) -> HashMap<u64, u32> {
    let mut ngrams = HashMap::new();
    for t in texts {
        let ids: Vec<u32> = std::iter::once(SPACE).chain(text::encode(t)).collect();
        for i in 1..ids.len() {
            for n in 1..=ORDER.min(i + 1) {
                *ngrams.entry(pack(&ids[i + 1 - n..=i])).or_insert(0) += 1;
            }
        }
    }
    ngrams
}

/// Writes `<dir>/lm.<lang>.bin` from the transcripts in `<prefix>.tsv` (written by `prep`).
pub fn build(prefix: &str, dir: &Path) -> Result<()> {
    let index = fs::read_to_string(format!("{prefix}.tsv")).with_context(|| format!("reading {prefix}.tsv"))?;
    let rows: Vec<(usize, &str)> = index
        .lines()
        .filter_map(|l| {
            let mut p = l.splitn(4, '\t').skip(2); // offset, frames, lang, text
            Some((p.next()?.parse().ok()?, p.next()?))
        })
        .collect();
    fs::create_dir_all(dir)?;
    for (i, lang) in LANGS.iter().enumerate() {
        let ngrams = count(rows.iter().filter(|r| r.0 == i).map(|r| r.1));
        let mut out = Vec::with_capacity(ngrams.len() * 12);
        for (k, n) in &ngrams {
            out.extend(k.to_le_bytes());
            out.extend(n.to_le_bytes());
        }
        let path = dir.join(format!("lm.{lang}.bin"));
        fs::write(&path, out)?;
        eprintln!("{}: {} n-grams", path.display(), ngrams.len());
    }
    Ok(())
}

fn load(path: &Path) -> Result<Lm> {
    let raw = fs::read(path)?;
    let ngrams = raw.chunks_exact(12).map(|r| (u64::from_le_bytes(r[..8].try_into().unwrap()), u32::from_le_bytes(r[8..].try_into().unwrap()))).collect();
    Ok(Lm::new(ngrams))
}

fn lse(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    if m == NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
}

/// Turns CTC logits into text: beam search with the utterance language's LM when loaded,
/// otherwise greedy.
pub struct Decoder {
    lms: Vec<Option<Lm>>,
    alpha: f32, // LM weight
    beta: f32,  // bonus per emitted character
}

impl Decoder {
    pub fn greedy() -> Self {
        Self { lms: LANGS.iter().map(|_| None).collect(), alpha: 0.0, beta: 0.0 }
    }

    /// LMs from `dir`; weights from the flags, else `<dir>/decode` ("alpha beta", written by tuning), else defaults.
    pub fn load(dir: &Path, alpha: Option<f64>, beta: Option<f64>) -> Result<Self> {
        let lms = LANGS.iter().map(|l| dir.join(format!("lm.{l}.bin"))).map(|p| if p.exists() { load(&p).map(Some) } else { Ok(None) }).collect::<Result<_>>()?;
        let saved: Vec<f64> = fs::read_to_string(dir.join("decode")).unwrap_or_default().split_whitespace().filter_map(|x| x.parse().ok()).collect();
        let (a, b) = (saved.first().copied().unwrap_or(0.5), saved.get(1).copied().unwrap_or(1.0));
        Ok(Self { lms, alpha: alpha.unwrap_or(a) as f32, beta: beta.unwrap_or(b) as f32 })
    }

    /// `logits` [t, v] row-major for one utterance, `lang` its (predicted) language id.
    pub fn decode(&self, logits: &[f32], v: usize, lang: usize) -> String {
        let Some(lm) = &self.lms[lang] else {
            let ids: Vec<u32> = logits.chunks(v).map(|r| (0..v).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap() as u32).collect();
            return text::decode(&ids);
        };
        // prefix (from SPACE) -> (ln P ending in blank, ln P ending in a char, LM + bonus score)
        let mut beams: HashMap<Vec<u32>, (f32, f32, f32)> = HashMap::from([(vec![SPACE], (0.0, NEG, 0.0))]);
        for row in logits.chunks(v) {
            let max = row.iter().cloned().fold(NEG, f32::max);
            let z = max + row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
            let lp = |c: usize| row[c] - z;
            let mut next: HashMap<Vec<u32>, (f32, f32, f32)> = HashMap::new();
            for (prefix, &(pb, pnb, score)) in &beams {
                let last = *prefix.last().unwrap();
                let e = next.entry(prefix.clone()).or_insert((NEG, NEG, score));
                e.0 = lse(e.0, lse(pb, pnb) + lp(0));
                for c in 1..v {
                    let p = lp(c);
                    if p < PRUNE {
                        continue;
                    }
                    let c = c as u32;
                    // Same char without a blank between merges; so does a space after a space.
                    if c == last {
                        let e = next.get_mut(prefix).unwrap();
                        e.1 = lse(e.1, pnb + p);
                    }
                    let from = if c == last { pb } else { lse(pb, pnb) };
                    if c == SPACE && last == SPACE {
                        let e = next.get_mut(prefix).unwrap();
                        e.1 = lse(e.1, from + p);
                        continue;
                    }
                    let mut longer = prefix.clone();
                    longer.push(c);
                    let s = score + self.alpha * lm.logprob(prefix, c) + self.beta;
                    let e = next.entry(longer).or_insert((NEG, NEG, s));
                    e.1 = lse(e.1, from + p);
                }
            }
            let mut ranked: Vec<_> = next.into_iter().collect();
            ranked.sort_by(|a, b| (lse(b.1.0, b.1.1) + b.1.2).total_cmp(&(lse(a.1.0, a.1.1) + a.1.2)));
            ranked.truncate(BEAM);
            beams = ranked.into_iter().collect();
        }
        let best = beams.iter().max_by(|a, b| (lse(a.1.0, a.1.1) + a.1.2).total_cmp(&(lse(b.1.0, b.1.1) + b.1.2))).unwrap().0;
        text::from_ids(&best[1..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lm_and_beam() {
        let lm = Lm::new(count(["the cat sat", "the cat ran", "a cat sat"].into_iter()));
        let h = |s: &str| std::iter::once(SPACE).chain(text::encode(s)).collect::<Vec<_>>();
        // Seen continuation beats unseen; probabilities over the vocab sum to 1.
        assert!(lm.logprob(&h("the c"), text::encode("a")[0]) > lm.logprob(&h("the c"), text::encode("o")[0]));
        let total: f32 = (1..text::vocab_size() as u32).map(|c| lm.logprob(&h("the ca"), c).exp()).sum();
        assert!((total - 1.0).abs() < 1e-4, "{total}");

        // Acoustics are ambiguous between "cat" and "cot" at the vowel; the LM settles it.
        let v = text::vocab_size();
        let frame = |probs: &[(&str, f32)]| -> Vec<f32> {
            let mut r = vec![-20.0; v];
            for (ch, p) in probs {
                r[if ch.is_empty() { 0 } else { text::encode(ch)[0] as usize }] = p.ln();
            }
            r
        };
        let logits: Vec<f32> = [
            frame(&[("c", 0.9), ("", 0.1)]),
            frame(&[("a", 0.45), ("o", 0.55)]),
            frame(&[("t", 0.9), ("", 0.1)]),
        ]
        .concat();
        assert_eq!(Decoder::greedy().decode(&logits, v, 0), "cot");
        let d = Decoder { lms: vec![Some(lm), None, None], alpha: 1.0, beta: 0.0 };
        assert_eq!(d.decode(&logits, v, 0), "cat");
        // Repeated letters need a blank between them; "ll" survives.
        let ll: Vec<f32> = [frame(&[("l", 1.0)]), frame(&[("", 1.0)]), frame(&[("l", 1.0)])].concat();
        assert_eq!(d.decode(&ll, v, 0), "ll");
    }
}
