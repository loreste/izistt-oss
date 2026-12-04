//! HTTP and WebSocket API for the Parakeet engine.
//!
//! - `POST /v1/listen`: body is an audio file in any format ffmpeg reads; replies with JSON:
//!   text, language, language_confidence, words [{word, start, end}] and duration (seconds).
//! - `GET /v1/listen` (WebSocket): send binary frames of 16 kHz mono 16-bit little-endian PCM;
//!   receives `{"type": "partial" | "final", "start", "end", "text", "language", "words", ...}`.
//!   A partial result covers the utterance in progress, about once a second (less often when
//!   the machine can't keep up); a final one comes when the speaker pauses. Send the text `{"type": "CloseStream"}` (or close) to flush.
//! - `GET /health`: `ok`.
use crate::{
    audio::SAMPLE_RATE,
    parakeet::{Endpointer, Parakeet, Transcript, s16le},
};
use anyhow::{Context, Result};
use std::{
    io::Read,
    path::Path,
    sync::{Arc, Mutex},
};
use tiny_http::{Header, Method, Request, Response, Server};
use tungstenite::{Message, WebSocket, protocol::Role};

const MAX_UPLOAD: usize = 1 << 30;
const PARTIAL_EVERY: usize = SAMPLE_RATE; // samples of new audio between partial results, at least

// ponytail: one recognition at a time on the model; batch concurrent requests if one GPU saturates.
type Model = Arc<Mutex<Parakeet>>;

pub fn serve(dir: &Path, listen: &str) -> Result<()> {
    let model: Model = Arc::new(Mutex::new(Parakeet::load(dir, &crate::train::device())?));
    let server = Server::http(listen).map_err(|e| anyhow::anyhow!("listening on {listen}: {e}"))?;
    eprintln!("listening on http://{listen}");
    for req in server.incoming_requests() {
        let model = model.clone();
        std::thread::spawn(move || {
            let what = format!("{} {}", req.method(), req.url());
            if let Err(e) = handle(req, &model) {
                eprintln!("{what}: {e:#}");
            }
        });
    }
    Ok(())
}

fn handle(mut req: Request, model: &Model) -> Result<()> {
    let path = req.url().split('?').next().unwrap_or("").to_string();
    let header = |req: &Request, name: &str| req.headers().iter().find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name)).map(|h| h.value.as_str().to_string());
    match (req.method(), path.as_str()) {
        (Method::Get, "/health") => Ok(req.respond(Response::from_string("ok"))?),
        (Method::Get, "/v1/listen") if header(&req, "Upgrade").is_some_and(|u| u.eq_ignore_ascii_case("websocket")) => {
            let key = header(&req, "Sec-WebSocket-Key").context("no Sec-WebSocket-Key")?;
            let accept = tungstenite::handshake::derive_accept_key(key.as_bytes());
            let resp = Response::empty(101).with_header(Header::from_bytes("Sec-WebSocket-Accept", accept).unwrap());
            let ws = WebSocket::from_raw_socket(req.upgrade("websocket", resp), Role::Server, None);
            live(ws, model)
        }
        (Method::Post, "/v1/listen") => {
            let mut body = vec![];
            req.as_reader().take(MAX_UPLOAD as u64 + 1).read_to_end(&mut body)?;
            let reply = if body.len() > MAX_UPLOAD {
                Response::from_string("audio over 1 GB").with_status_code(413)
            } else {
                match file(&body, model) {
                    Ok(j) => json(j),
                    Err(e) => Response::from_string(format!("{e:#}")).with_status_code(400),
                }
            };
            Ok(req.respond(reply)?)
        }
        _ => Ok(req.respond(Response::from_string("not found").with_status_code(404))?),
    }
}

fn json(j: serde_json::Value) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(j.to_string()).with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
}

/// Whole file: through a temporary file, since some containers (mp4) can't be read from a pipe.
fn file(body: &[u8], model: &Model) -> Result<serde_json::Value> {
    let tmp = std::env::temp_dir().join(format!("izistt-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::write(&tmp, body)?;
    let pcm = crate::audio::load(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let pcm = pcm?;
    let mut j = model.lock().unwrap().transcribe(&pcm)?.json(0.0);
    j["duration"] = (pcm.len() as f64 / SAMPLE_RATE as f64).into();
    Ok(j)
}

fn result(kind: &str, start: usize, pcm: &[f32], t: &Transcript) -> Message {
    let sec = |s: usize| (s as f64 / SAMPLE_RATE as f64 * 100.0).round() / 100.0;
    let mut j = t.json(start as f32 / SAMPLE_RATE as f32);
    j["type"] = kind.into();
    j["start"] = sec(start).into();
    j["end"] = sec(start + pcm.len()).into();
    Message::text(j.to_string())
}

fn live<S: Read + std::io::Write>(mut ws: WebSocket<S>, model: &Model) -> Result<()> {
    // `gap`: audio to wait for between partials, at least twice what the last one took to compute,
    // so a slow machine never falls behind the speaker.
    let (mut ep, mut bytes, mut fresh, mut gap) = (Endpointer::default(), vec![], 0, PARTIAL_EVERY);
    loop {
        let done = match ws.read() {
            Ok(Message::Binary(b)) => {
                bytes.extend_from_slice(&b);
                false
            }
            Ok(Message::Text(t)) => t.contains("CloseStream"),
            Ok(Message::Close(_)) | Err(tungstenite::Error::ConnectionClosed) => true,
            Ok(_) => false,
            Err(e) => return Err(e.into()),
        };
        let pcm = s16le(&mut bytes);
        fresh += pcm.len();
        let mut utts = ep.push(&pcm);
        if done {
            utts.extend(ep.finish());
        }
        for (start, u) in utts {
            let t = model.lock().unwrap().transcribe(&u)?;
            if !t.text.is_empty() {
                ws.send(result("final", start, &u, &t))?;
            }
            fresh = 0;
        }
        // Partials are best effort: skipped while the model is busy with someone's final.
        if fresh >= gap
            && let Some((start, u)) = ep.pending()
            && let Ok(m) = model.try_lock()
        {
            let t0 = std::time::Instant::now();
            let t = m.transcribe(u)?;
            drop(m);
            gap = PARTIAL_EVERY.max((2.0 * t0.elapsed().as_secs_f64() * SAMPLE_RATE as f64) as usize);
            if !t.text.is_empty() {
                ws.send(result("partial", start, u, &t))?;
            }
            fresh = 0;
        }
        if done {
            let _ = ws.close(None);
            while ws.read().is_ok() {} // until the close handshake completes
            return Ok(());
        }
    }
}
