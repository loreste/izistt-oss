mod audio;
mod ctc;
mod data;
mod lm;
mod model;
mod parakeet;
mod server;
mod stream;
mod text;
mod train;

use anyhow::{Context, Result, bail};
use std::path::Path;

const USAGE: &str = "usage:
  izistt prep <manifest.tsv> <out_prefix>          manifest lines: audio_path<TAB>lang<TAB>transcript (lang: en|es|fr|ht)
  izistt train <train_prefix> <dev_prefix> <model_dir> [--batch-frames 5000] [--epochs 50] [--lr 1e-3] [--warmup 2500] [--accum 4]
  izistt lm <train_prefix> <model_dir>            build per-language character LMs from training transcripts
  izistt eval <model_dir> <prefix> [--batch-frames 5000] [--lm-weight A] [--bonus B]
      (Parakeet model_dir: izistt eval <model_dir> <manifest.tsv> [--every N], every N-th line)
  izistt transcribe <model_dir> <audio>... [--lm-weight A] [--bonus B]   prints path, language, confidence, text
      (a model_dir holding Parakeet's model.safetensors + tokenizer.json: language is ? without lid.safetensors;
       --format json adds word times)
  izistt stream <model_dir>                        live: 16 kHz mono s16le PCM on stdin, e.g.
      ffmpeg -loglevel quiet -f avfoundation -i :0 -ac 1 -ar 16000 -f s16le - | izistt stream model
      (Parakeet model_dir: one line per utterance, start<TAB>end<TAB>language<TAB>p<TAB>text, after each pause)
  izistt serve <parakeet_model_dir> [--listen 127.0.0.1:8080]   HTTP + WebSocket API (see src/server.rs)";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut pos, mut flags) = (vec![], vec![]);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.strip_prefix("--") {
            Some(k) => flags.push((k, it.next().with_context(|| format!("--{k} needs a value"))?)),
            None => pos.push(a.as_str()),
        }
    }
    let flag = |name: &str, default: &str| -> Result<f64> {
        let v = flags.iter().find(|(k, _)| *k == name).map_or(default, |(_, v)| v.as_str());
        v.parse().with_context(|| format!("--{name} {v}"))
    };
    let batch_frames = flag("batch-frames", "5000")? as usize;
    let given = |name: &str| flags.iter().any(|(k, _)| *k == name);
    let decoder = |dir: &str| {
        let opt = |name| -> Result<Option<f64>> { Ok(if given(name) { Some(flag(name, "")?) } else { None }) };
        lm::Decoder::load(Path::new(dir), opt("lm-weight")?, opt("bonus")?)
    };
    match pos.as_slice() {
        ["prep", manifest, out] => data::prep(Path::new(manifest), out),
        ["train", tr, dv, dir] => {
            let o = train::Opts { batch_frames, epochs: flag("epochs", "50")? as usize, lr: flag("lr", "1e-3")?, warmup: flag("warmup", "2500")? as usize, accum: (flag("accum", "4")? as usize).max(1) };
            train::train(tr, dv, Path::new(dir), &o)
        }
        ["lm", prefix, dir] => lm::build(prefix, Path::new(dir)),
        ["eval", dir, manifest] if Path::new(dir).join("tokenizer.json").exists() => parakeet::eval(Path::new(dir), manifest, flag("every", "1")? as usize),
        ["eval", dir, prefix] => train::eval(Path::new(dir), prefix, batch_frames, &decoder(dir)?),
        ["transcribe", dir, files @ ..] if !files.is_empty() && Path::new(dir).join("tokenizer.json").exists() => parakeet::transcribe(Path::new(dir), files, flags.iter().any(|(k, v)| *k == "format" && v.as_str() == "json")),
        ["transcribe", dir, files @ ..] if !files.is_empty() => train::transcribe(Path::new(dir), files, &decoder(dir)?),
        ["stream", dir] if Path::new(dir).join("tokenizer.json").exists() => parakeet::stream(Path::new(dir)),
        ["stream", dir] => train::stream(Path::new(dir)),
        ["serve", dir] => server::serve(Path::new(dir), flags.iter().find(|(k, _)| *k == "listen").map_or("127.0.0.1:8080", |(_, v)| v.as_str())),
        _ => bail!("{USAGE}"),
    }
}
