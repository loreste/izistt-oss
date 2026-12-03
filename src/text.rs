//! Shared EN/ES/FR/HT character vocabulary (id 0 = CTC blank) and language labels.
//! New characters and languages go at the end, so a trained model's ids stay valid and its
//! output layers can be grown (see `train::load`).
const CHARS: &str = " 'abcdefghijklmnopqrstuvwxyzàâäæçéèêëîïôöœùûüÿñáíóúò";
pub const LANGS: [&str; 4] = ["en", "es", "fr", "ht"];

pub fn vocab_size() -> usize {
    CHARS.chars().count() + 1
}

pub fn lang_id(code: &str) -> Option<u32> {
    LANGS.iter().position(|&l| l == code).map(|i| i as u32)
}

/// Lowercase, map hyphens/whitespace to single spaces, drop anything outside the vocab.
pub fn normalise(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars().flat_map(char::to_lowercase) {
        let c = match c {
            '’' | '‘' | '`' => '\'',
            c if c.is_whitespace() || c == '-' => ' ',
            c => c,
        };
        if CHARS.contains(c) && !(c == ' ' && (out.is_empty() || out.ends_with(' '))) {
            out.push(c);
        }
    }
    out.truncate(out.trim_end().len());
    out
}

/// Expects normalised text.
pub fn encode(text: &str) -> Vec<u32> {
    text.chars().filter_map(|c| CHARS.chars().position(|x| x == c)).map(|i| i as u32 + 1).collect()
}

/// Incremental greedy CTC decoding: merge repeats, drop blanks, across chunk boundaries.
#[derive(Default)]
pub struct CtcDecoder {
    prev: u32,
    pub text: String,
}

impl CtcDecoder {
    /// Feed per-frame argmax ids; returns the newly emitted text.
    pub fn push(&mut self, ids: &[u32]) -> String {
        let chars: Vec<char> = CHARS.chars().collect();
        let start = self.text.len();
        for &id in ids {
            if id != self.prev && id != 0 {
                let c = chars[id as usize - 1];
                if !(c == ' ' && (self.text.is_empty() || self.text.ends_with(' '))) {
                    self.text.push(c);
                }
            }
            self.prev = id;
        }
        self.text[start..].to_string()
    }
}

/// Label ids (no blanks, repeats kept) to text.
pub fn from_ids(ids: &[u32]) -> String {
    let chars: Vec<char> = CHARS.chars().collect();
    ids.iter().map(|&i| chars[i as usize - 1]).collect::<String>().trim().to_string()
}

pub fn decode(frame_ids: &[u32]) -> String {
    let mut d = CtcDecoder::default();
    d.push(frame_ids);
    d.text.trim_end().to_string()
}

pub fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let next = (diag + (x != y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let t = normalise("  L’Été  Mañana-ya, HELLO! ");
        assert_eq!(t, "l'été mañana ya hello");
        let ids = encode(&t);
        let framed: Vec<u32> = ids.iter().flat_map(|&i| [i, i, 0]).collect();
        assert_eq!(decode(&framed), t);
        // Chunked decoding: a repeat spanning the boundary must still merge.
        let mut d = CtcDecoder::default();
        let (a, b) = framed.split_at(4);
        assert_eq!(d.push(a) + &d.push(b), t);
        assert_eq!(edit_distance(b"kitten", b"sitting"), 3);
        assert_eq!(lang_id("fr"), Some(2));
    }
}
