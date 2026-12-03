//! CTC loss with an analytic gradient (forward-backward in log space).
const NEG: f32 = f32::NEG_INFINITY;

fn lse(a: f32, b: f32) -> f32 {
    if a == NEG {
        return b;
    }
    if b == NEG {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Negative log-likelihood of `labels` and its gradient w.r.t. the pre-softmax
/// `logits` ([t, v] row-major). `None` if the labels can't fit in `t` frames.
pub fn ctc(logits: &[f32], v: usize, labels: &[u32]) -> Option<(f32, Vec<f32>)> {
    let t = logits.len() / v;
    if t == 0 {
        return None;
    }
    let lp: Vec<f32> = logits
        .chunks(v)
        .flat_map(|row| {
            let m = row.iter().cloned().fold(NEG, f32::max);
            let z = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
            row.iter().map(move |x| x - z)
        })
        .collect();
    let ext: Vec<usize> = (0..2 * labels.len() + 1).map(|s| if s % 2 == 0 { 0 } else { labels[s / 2] as usize }).collect();
    let n = ext.len();
    let skip = |s: usize| s >= 2 && ext[s] != 0 && ext[s] != ext[s - 2];

    // alpha includes the emission at frame i, beta excludes it.
    let mut alpha = vec![NEG; t * n];
    alpha[0] = lp[ext[0]];
    if n > 1 {
        alpha[1] = lp[ext[1]];
    }
    for i in 1..t {
        for s in 0..n {
            let p = (i - 1) * n;
            let mut a = alpha[p + s];
            if s >= 1 {
                a = lse(a, alpha[p + s - 1]);
            }
            if skip(s) {
                a = lse(a, alpha[p + s - 2]);
            }
            alpha[i * n + s] = a + lp[i * v + ext[s]];
        }
    }
    let last = (t - 1) * n;
    let logp = if n > 1 { lse(alpha[last + n - 1], alpha[last + n - 2]) } else { alpha[last] };
    if !logp.is_finite() {
        return None;
    }

    let mut beta = vec![NEG; t * n];
    beta[last + n - 1] = 0.0;
    if n > 1 {
        beta[last + n - 2] = 0.0;
    }
    for i in (0..t - 1).rev() {
        for s in 0..n {
            let next = |s2: usize| beta[(i + 1) * n + s2] + lp[(i + 1) * v + ext[s2]];
            let mut b = next(s);
            if s + 1 < n {
                b = lse(b, next(s + 1));
            }
            if s + 2 < n && skip(s + 2) {
                b = lse(b, next(s + 2));
            }
            beta[i * n + s] = b;
        }
    }

    // d(-logp)/d(logit) = softmax - posterior occupancy.
    let mut grad: Vec<f32> = lp.iter().map(|x| x.exp()).collect();
    for i in 0..t {
        for s in 0..n {
            let o = alpha[i * n + s] + beta[i * n + s] - logp;
            if o > -40.0 {
                grad[i * v + ext[s]] -= o.exp();
            }
        }
    }
    Some((-logp, grad))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Brute force: sum over every path that collapses to `labels`.
    fn brute(logits: &[f32], v: usize, labels: &[u32]) -> f32 {
        let t = logits.len() / v;
        let lp: Vec<Vec<f32>> = logits
            .chunks(v)
            .map(|r| {
                let z = r.iter().map(|x| x.exp()).sum::<f32>().ln();
                r.iter().map(|x| x - z).collect()
            })
            .collect();
        let mut total = 0f64;
        for code in 0..v.pow(t as u32) {
            let path: Vec<u32> = (0..t).map(|i| (code / v.pow(i as u32) % v) as u32).collect();
            let mut out = vec![];
            let mut prev = 0;
            for &p in &path {
                if p != prev && p != 0 {
                    out.push(p);
                }
                prev = p;
            }
            if out == labels {
                total += path.iter().enumerate().map(|(i, &p)| lp[i][p as usize] as f64).sum::<f64>().exp();
            }
        }
        -(total.ln() as f32)
    }

    #[test]
    fn matches_brute_force_and_finite_differences() {
        let (t, v) = (5, 3);
        let logits: Vec<f32> = (0..t * v).map(|i| ((i * 7919 % 13) as f32 - 6.0) / 3.0).collect();
        for labels in [vec![1, 2], vec![1, 1], vec![2]] {
            let (loss, grad) = ctc(&logits, v, &labels).unwrap();
            assert!((loss - brute(&logits, v, &labels)).abs() < 1e-4, "{labels:?}");
            for k in 0..logits.len() {
                let mut l2 = logits.clone();
                l2[k] += 1e-2;
                let num = (ctc(&l2, v, &labels).unwrap().0 - loss) / 1e-2;
                assert!((num - grad[k]).abs() < 2e-2, "grad {k}: {num} vs {}", grad[k]);
            }
        }
        assert!(ctc(&logits[..v], v, &[1, 1]).is_none()); // needs 3 frames
    }
}
