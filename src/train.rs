//! Training loop, evaluation and inference.
use crate::{
    audio::{self, N_MELS, SAMPLE_RATE},
    ctc::ctc,
    data::{Batch, Corpus, Rng},
    lm::Decoder,
    model::{Model, out_len},
    stream::Stream,
    text,
};
use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor, TensorId, Var, backprop::GradStore};
use candle_nn::{Init, VarBuilder, VarMap};
use std::{
    collections::HashMap,
    fs,
    io::{Read, Write},
    path::Path,
    sync::Arc,
    thread,
    time::Instant,
};

const CLIP: f32 = 5.0;
const EVAL_EVERY: usize = 10_000; // batches
const LANG_WEIGHT: f32 = 1.0; // language-ID cross-entropy relative to per-utterance CTC

pub struct Opts {
    pub batch_frames: usize,
    pub epochs: usize,
    pub lr: f64,
    pub warmup: usize, // optimiser updates
    pub accum: usize,  // batches per optimiser update
}

pub fn device() -> Device {
    Device::new_cuda(0).or_else(|_| Device::new_metal(0)).unwrap_or(Device::Cpu)
}

/// Builds the model, loading `<dir>/model.safetensors` if present.
fn load(dir: &Path, dev: &Device) -> Result<(Model, VarMap, bool)> {
    let varmap = VarMap::new();
    let model = Model::new(VarBuilder::from_varmap(&varmap, DType::F32, dev))?;
    let weights = dir.join("model.safetensors");
    let found = weights.exists();
    if found {
        let saved = candle_core::safetensors::load(&weights, dev)?;
        for (name, var) in varmap.data().lock().expect("varmap lock").iter() {
            let old = saved.get(name).with_context(|| format!("{name} missing from {}", weights.display()))?;
            var.set(&grow(old, var.as_tensor()).with_context(|| format!("loading {name}"))?)?;
        }
    }
    Ok((model, varmap, found))
}

/// A saved tensor with fewer rows than the model's (an output layer from before a character or
/// language was added) keeps its trained rows; the added rows keep their fresh initialisation.
fn grow(old: &Tensor, new: &Tensor) -> Result<Tensor> {
    if old.dims() == new.dims() {
        return Ok(old.clone());
    }
    let (o, n) = (old.dims(), new.dims());
    ensure!(o.len() == n.len() && o[1..] == n[1..] && o[0] < n[0], "saved shape {o:?} doesn't fit {n:?}");
    Ok(Tensor::cat(&[old, &new.narrow(0, o[0], n[0] - o[0])?], 0)?)
}

fn forward(model: &Model, b: &Batch, dev: &Device, train: bool) -> Result<(Tensor, Tensor)> {
    let x = Tensor::from_slice(&b.feats, (b.lens.len(), b.frames, N_MELS), dev)?;
    Ok(model.forward(&x, &b.lens, train)?)
}

/// Transcripts (one decoding thread per utterance) and predicted language ids.
fn infer(model: &Model, b: &Batch, dev: &Device, decoder: &Decoder) -> Result<(Vec<String>, Vec<u32>)> {
    let (logits, lang) = forward(model, b, dev, false)?;
    let (_, t, v) = logits.dims3()?;
    let host: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    let langs: Vec<u32> = lang.argmax(D::Minus1)?.to_vec1()?;
    let texts = thread::scope(|s| {
        let handles: Vec<_> = (0..b.lens.len())
            .map(|i| {
                let (rows, lang) = (&host[i * t * v..(i * t + out_len(b.lens[i])) * v], langs[i] as usize);
                s.spawn(move || decoder.decode(rows, v, lang))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("decode thread panicked")).collect()
    });
    Ok((texts, langs))
}

const BETA1: f64 = 0.9;
const BETA2: f64 = 0.98;
const EPS: f64 = 1e-9;
const WEIGHT_DECAY: f64 = 1e-3;

/// AdamW, the same update as candle's, with its moments in a VarMap so they are checkpointed
/// and a resumed run continues smoothly.
struct AdamW {
    params: Vec<(Var, Var, Var)>, // weight, first moment, second moment
    moments: VarMap,
    t: i32,
    lr: f64,
}

impl AdamW {
    fn new(varmap: &VarMap, saved: &Path, step: usize) -> Result<Self> {
        let mut moments = VarMap::new();
        let mut params = vec![];
        for (name, w) in varmap.data().lock().expect("varmap lock").iter() {
            let zeros = |p: &str| -> Result<Var> {
                let key = format!("{p}.{name}");
                moments.get(w.shape(), &key, Init::Const(0.), w.dtype(), w.device())?;
                Ok(moments.data().lock().expect("varmap lock")[&key].clone())
            };
            params.push((w.clone(), zeros("m")?, zeros("v")?));
        }
        // Without saved moments (or with an older checkpoint), restart bias correction too.
        let t = if saved.exists() {
            moments.load(saved)?;
            step as i32
        } else {
            0
        };
        Ok(Self { params, moments, t, lr: 0.0 })
    }

    fn step(&mut self, grads: &GradStore) -> Result<()> {
        self.t += 1;
        let (scale_m, scale_v) = (1. / (1. - BETA1.powi(self.t)), 1. / (1. - BETA2.powi(self.t)));
        for (w, m, v) in &self.params {
            let Some(g) = grads.get(w) else { continue };
            let next_m = ((m.as_tensor() * BETA1)? + (g * (1. - BETA1))?)?;
            let next_v = ((v.as_tensor() * BETA2)? + (g.sqr()? * (1. - BETA2))?)?;
            let update = ((&next_m * scale_m)? / ((&next_v * scale_v)?.sqrt()? + EPS)?)?;
            w.set(&((w.as_tensor() * (1. - self.lr * WEIGHT_DECAY))? - (update * self.lr)?)?)?;
            m.set(&next_m)?;
            v.set(&next_v)?;
        }
        Ok(())
    }
}

/// Write to temporary files and rename, so a crash mid-save never leaves a corrupt checkpoint.
fn save(dir: &Path, varmap: &VarMap, opt: &AdamW, n_step: usize) -> Result<()> {
    varmap.save(dir.join("model.tmp"))?;
    opt.moments.save(dir.join("optim.tmp"))?;
    fs::rename(dir.join("model.tmp"), dir.join("model.safetensors"))?;
    fs::rename(dir.join("optim.tmp"), dir.join("optim.safetensors"))?;
    Ok(fs::write(dir.join("step"), n_step.to_string())?)
}

/// One batch's backward pass. Weight gradients are added into `acc`, except on the batch that
/// completes an update (`last`): then the sums are folded into its GradStore, which is returned.
/// Only weight gradients are kept across batches; a whole GradStore also holds one per activation. CTC and language-ID gradients are computed on CPU (CTC
/// one thread per utterance) and injected via the surrogate `sum(logits * grad)`, whose d/dlogits is `grad`.
fn accumulate(model: &Model, varmap: &VarMap, acc: &mut HashMap<TensorId, Tensor>, last: bool, b: &Batch, dev: &Device) -> Result<(f32, Option<GradStore>)> {
    let (logits, lang) = forward(model, b, dev, true)?;
    let (n, t, v) = logits.dims3()?;
    let host: Vec<f32> = logits.detach().flatten_all()?.to_vec1()?;
    let results: Vec<_> = thread::scope(|s| {
        let handles: Vec<_> = (0..n)
            .map(|i| {
                let slice = &host[i * t * v..(i * t + out_len(b.lens[i])) * v];
                let target = &b.targets[i];
                s.spawn(move || ctc(slice, v, target))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("ctc thread panicked")).collect()
    });
    let mut grad = vec![0f32; n * t * v];
    let mut loss = 0f32;
    for (i, r) in results.into_iter().enumerate() {
        if let Some((l, g)) = r {
            loss += l / n as f32;
            grad[i * t * v..][..g.len()].iter_mut().zip(g).for_each(|(d, g)| *d = g / n as f32);
        }
    }
    // Softmax cross-entropy for language: d/dlogits = softmax - onehot.
    let k = text::LANGS.len();
    let mut lang_grad: Vec<f32> = lang.detach().to_vec2::<f32>()?.concat();
    for (i, row) in lang_grad.chunks_mut(k).enumerate() {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|x| (x - max).exp()).sum();
        loss += LANG_WEIGHT * (z.ln() + max - row[b.langs[i] as usize]) / n as f32;
        row.iter_mut().for_each(|x| *x = (*x - max).exp() / z);
        row[b.langs[i] as usize] -= 1.0;
        row.iter_mut().for_each(|x| *x *= LANG_WEIGHT / n as f32);
    }
    let surrogate = ((logits * Tensor::from_vec(grad, (n, t, v), dev)?)?.sum_all()? + (lang * Tensor::from_vec(lang_grad, (n, k), dev)?)?.sum_all()?)?;
    let mut grads = surrogate.backward()?;
    for v in varmap.all_vars() {
        let Some(g) = grads.get(&v) else { continue };
        let total = match acc.remove(&v.id()) {
            Some(a) => (a + g)?,
            None => g.clone(),
        };
        if last {
            grads.insert(&v, total);
        } else {
            acc.insert(v.id(), total);
        }
    }
    Ok((loss, last.then_some(grads)))
}

/// Averages `k` accumulated batches, clips, and updates. Returns false if the gradient was non-finite.
fn update(varmap: &VarMap, opt: &mut AdamW, mut grads: GradStore, k: usize) -> Result<bool> {
    let vars = varmap.all_vars();
    for v in &vars {
        if let Some(g) = grads.remove(v) {
            grads.insert(v, (g / k as f64)?);
        }
    }
    let sq = vars.iter().filter_map(|v| grads.get(v)).map(|g| g.sqr()?.sum_all()).collect::<candle_core::Result<Vec<_>>>()?;
    let norm = Tensor::stack(&sq, 0)?.sum_all()?.to_scalar::<f32>()?.sqrt();
    if !norm.is_finite() {
        return Ok(false); // skip the update rather than poison the weights
    }
    if norm > CLIP {
        for v in &vars {
            if let Some(g) = grads.remove(v) {
                grads.insert(v, (g * (CLIP / norm) as f64)?);
            }
        }
    }
    opt.step(&grads)?;
    Ok(true)
}

pub fn train(train_prefix: &str, dev_prefix: &str, dir: &Path, o: &Opts) -> Result<()> {
    fs::create_dir_all(dir)?;
    let dev = device();
    let (model, varmap, resumed) = load(dir, &dev)?;
    let step_file = dir.join("step");
    let mut n_step: usize = if resumed { fs::read_to_string(&step_file).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0) } else { 0 };
    let corpus = Arc::new(Corpus::open(train_prefix)?);
    let dev_corpus = Corpus::open(dev_prefix)?;
    // n_step counts batches (the resume position); the optimiser counts updates.
    let mut opt = AdamW::new(&varmap, &dir.join("optim.safetensors"), n_step / o.accum)?;
    let mut acc = HashMap::new();
    let n_params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
    eprintln!("device {dev:?}, {:.1}M params, resuming at step {n_step}", n_params as f64 / 1e6);

    let (mut sum, mut count, mut busy) = (0f32, 0usize, 0f64);
    let per_epoch = corpus.batches(o.batch_frames).len();
    ensure!(per_epoch > 0, "no usable training utterances");
    // Resume counts toward --epochs: continue the interrupted epoch with its remaining batch count.
    for epoch in n_step / per_epoch..o.epochs {
        let mut plan = corpus.batches(o.batch_frames);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (n_step as u64 + epoch as u64 + 1));
        rng.shuffle(&mut plan);
        plan.truncate(per_epoch - n_step % per_epoch);
        let (tx, rx) = std::sync::mpsc::sync_channel(4);
        let loader_corpus = corpus.clone();
        thread::spawn(move || {
            for ids in plan {
                // SpecAugment from the start keeps the model on the CTC blank plateau; add it once it has learned.
                if tx.send(loader_corpus.batch(&ids, (epoch > 0).then_some(&mut rng))).is_err() {
                    break;
                }
            }
        });
        for batch in rx {
            let batch = batch?;
            let t0 = Instant::now();
            let (l, grads) = accumulate(&model, &varmap, &mut acc, (n_step + 1).is_multiple_of(o.accum), &batch, &dev)?;
            sum += l;
            count += 1;
            n_step += 1;
            if let Some(grads) = grads {
                let s = (n_step / o.accum) as f64;
                let w = o.warmup as f64;
                opt.lr = o.lr * (s / w).min((w / s).sqrt()); // linear warmup, inverse-sqrt decay
                if !update(&varmap, &mut opt, grads, o.accum)? {
                    eprintln!("step {n_step}: non-finite gradient, skipped");
                }
            }
            busy += t0.elapsed().as_secs_f64();
            if n_step.is_multiple_of(50) {
                eprintln!("epoch {epoch} step {n_step} loss {:.3} lr {:.2e} {:.2} step/s", sum / count.max(1) as f32, opt.lr, 50.0 / busy);
                (sum, count, busy) = (0.0, 0, 0.0);
            }
            if n_step.is_multiple_of(2000) {
                save(dir, &varmap, &opt, n_step)?;
            }
            // A full-data epoch takes days; score the dev set often enough to catch a stall.
            if n_step.is_multiple_of(EVAL_EVERY) {
                eprintln!("step {n_step}: dev {}", evaluate(&model, &dev_corpus, o.batch_frames, &dev, &Decoder::greedy())?);
            }
        }
        save(dir, &varmap, &opt, n_step)?;
        eprintln!("epoch {epoch} done: dev {}", evaluate(&model, &dev_corpus, o.batch_frames, &dev, &Decoder::greedy())?);
    }
    Ok(())
}

/// "CER x% WER y% language z%".
fn evaluate(model: &Model, corpus: &Corpus, batch_frames: usize, dev: &Device, decoder: &Decoder) -> Result<String> {
    let (mut ce, mut cn, mut we, mut wn, mut lang_ok, mut n) = (0, 0, 0, 0, 0, 0);
    for ids in corpus.batches(batch_frames) {
        let b = corpus.batch(&ids, None)?;
        let (hyps, langs) = infer(model, &b, dev, decoder)?;
        for ((hyp, refr), (l, want)) in hyps.iter().zip(&b.texts).zip(langs.iter().zip(&b.langs)) {
            let (h, r): (Vec<char>, Vec<char>) = (hyp.chars().collect(), refr.chars().collect());
            ce += text::edit_distance(&h, &r);
            cn += r.len();
            let (h, r): (Vec<&str>, Vec<&str>) = (hyp.split(' ').collect(), refr.split(' ').collect());
            we += text::edit_distance(&h, &r);
            wn += r.len();
            lang_ok += (l == want) as usize;
            n += 1;
        }
    }
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    Ok(format!("CER {:.2}% WER {:.2}% language {:.2}%", pct(ce, cn), pct(we, wn), pct(lang_ok, n)))
}

fn load_trained(dir: &Path) -> Result<(Model, Device)> {
    let dev = device();
    let (model, _, found) = load(dir, &dev)?;
    ensure!(found, "no model.safetensors in {}", dir.display());
    Ok((model, dev))
}

pub fn eval(dir: &Path, prefix: &str, batch_frames: usize, decoder: &Decoder) -> Result<()> {
    let (model, dev) = load_trained(dir)?;
    println!("{}", evaluate(&model, &Corpus::open(prefix)?, batch_frames, &dev, decoder)?);
    Ok(())
}

fn report_speed(audio_samples: usize, compute: f64) {
    let secs = audio_samples as f64 / SAMPLE_RATE as f64;
    eprintln!("[{secs:.1} s audio in {compute:.2} s compute: {:.0}x faster than realtime]", secs / compute.max(1e-9));
}

/// Files go through the same streaming engine as live audio, so results match `stream`.
pub fn transcribe(dir: &Path, files: &[&str], decoder: &Decoder) -> Result<()> {
    let (model, dev) = load_trained(dir)?;
    for f in files {
        let pcm = audio::load(Path::new(f))?;
        let t0 = Instant::now();
        let mut s = Stream::new(&model, &dev);
        s.push(&pcm)?;
        s.finish()?;
        let (lang, p) = s.language()?.unwrap_or(("?", 0.0));
        let text = match text::lang_id(lang) {
            Some(l) => decoder.decode(&s.logits, text::vocab_size(), l as usize),
            None => s.text().to_string(),
        };
        println!("{f}\t{lang}\t{p:.2}\t{text}");
        report_speed(pcm.len(), t0.elapsed().as_secs_f64());
    }
    Ok(())
}

/// Live recognition of 16 kHz mono s16le PCM on stdin; text is printed as it is recognised
/// and the detected language whenever it changes.
pub fn stream(dir: &Path) -> Result<()> {
    let (model, dev) = load_trained(dir)?;
    let mut s = Stream::new(&model, &dev);
    let (mut stdin, mut stdout) = (std::io::stdin().lock(), std::io::stdout().lock());
    let (mut buf, mut bytes) = (vec![0u8; SAMPLE_RATE / 10 * 2], Vec::new()); // 100 ms reads
    let (mut samples, mut compute, mut shown) = (0usize, 0f64, "");
    loop {
        let n = stdin.read(&mut buf)?;
        let t0 = Instant::now();
        let new = if n == 0 {
            s.finish()?
        } else {
            bytes.extend_from_slice(&buf[..n]);
            let whole = bytes.len() / 2 * 2;
            let pcm: Vec<f32> = bytes[..whole].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
            bytes.drain(..whole);
            samples += pcm.len();
            s.push(&pcm)?
        };
        compute += t0.elapsed().as_secs_f64();
        write!(stdout, "{new}")?;
        stdout.flush()?;
        if let Some((lang, p)) = s.language()?
            && lang != shown
            && p > 0.8
        {
            eprintln!("\n[language: {lang} {p:.2}]");
            shown = lang;
        }
        if n == 0 {
            writeln!(stdout)?;
            report_speed(samples, compute);
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grow_keeps_trained_rows() -> Result<()> {
        let dev = Device::Cpu;
        let old = Tensor::new(&[[1f32, 2.], [3., 4.]], &dev)?;
        let new = Tensor::new(&[[0f32, 0.], [0., 0.], [5., 6.]], &dev)?;
        assert_eq!(grow(&old, &new)?.to_vec2::<f32>()?, [[1., 2.], [3., 4.], [5., 6.]]);
        assert!(grow(&new, &old).is_err());
        Ok(())
    }

    /// Autograd through the whole model (via the surrogate) must match finite differences of the CTC loss.
    #[test]
    fn model_gradient_matches_finite_differences() -> Result<()> {
        gradient_check(&Device::Cpu)?;
        // The training device too: GPU backends have their own backward kernels.
        let dev = device();
        if !dev.is_cpu() {
            gradient_check(&dev)?;
        }
        Ok(())
    }

    fn gradient_check(dev: &Device) -> Result<()> {
        let dev = dev.clone();
        let varmap = VarMap::new();
        let model = Model::new(VarBuilder::from_varmap(&varmap, DType::F32, &dev))?;
        let frames = 64;
        let x = Tensor::randn(0f32, 1., (1, frames, N_MELS), &dev)?;
        let labels = [3u32, 4, 5, 4];
        let loss = |m: &Model| -> Result<(f32, Tensor, Vec<f32>)> {
            let (logits, _) = m.forward(&x, &[frames], false)?;
            let (_, t, v) = logits.dims3()?;
            let (l, g) = ctc(&logits.flatten_all()?.to_vec1()?, v, &labels).expect("fits");
            Ok((l, logits, Tensor::from_vec(g, (1, t, v), &dev)?.to_vec3::<f32>()?.concat().concat()))
        };
        let (l0, logits, g) = loss(&model)?;
        let grads = (logits.clone() * Tensor::from_vec(g, logits.shape(), &dev)?)?.sum_all()?.backward()?;
        let data = varmap.data().lock().unwrap();
        let mut checked = 0;
        for name in ["head.weight", "block11.ff2.down.weight", "block5.att.q.weight", "block0.conv.depthwise", "input.weight"] {
            let var = &data[name];
            let ag: Vec<f32> = grads.get(var).expect(name).flatten_all()?.to_vec1()?;
            let w: Vec<f32> = var.flatten_all()?.to_vec1()?;
            // The coordinate with the largest autograd gradient, so FD noise is small relative to it.
            let k = (0..ag.len()).max_by(|&a, &b| ag[a].abs().total_cmp(&ag[b].abs())).unwrap();
            let eps = 1e-2;
            let mut w2 = w.clone();
            w2[k] += eps;
            var.set(&Tensor::from_vec(w2, var.shape(), &dev)?)?;
            let num = (loss(&model)?.0 - l0) / eps;
            var.set(&Tensor::from_vec(w, var.shape(), &dev)?)?;
            eprintln!("{name}[{k}]: autograd {:.4} finite-diff {num:.4}", ag[k]);
            assert!((num - ag[k]).abs() < 0.1 * ag[k].abs() + 1e-2, "{name}: autograd {} vs finite-diff {num}", ag[k]);
            checked += 1;
        }
        assert_eq!(checked, 5);
        Ok(())
    }
}
