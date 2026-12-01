//! Regression: the CPU split-attention path
//! (`scaled_dot_product_attention_sess`, which materializes the softmax matrix)
//! must lower correctly on RAYON.
//!
//! ClusterFun reported two symptoms on the DINOv3 ViT-S/16 graph:
//!
//! * `TGERR: attempting multiple stores` from `codegen::coalesce` while
//!   realizing the softmax;
//! * a 448 px image (789 tokens) exhausting memory (tens of GB) instead of
//!   using a few hundred MB.
//!
//! Both had the same root cause: a pointwise prologue staged inside a reduce
//! body was rebuilt without carrying its *realization* decision, so the reduce
//! body no longer referenced the reduce range. `reduce_unparented` then dropped
//! the reduction, and codegen emitted one store per element of the reduced axis
//! into the same address.

use autorust::engine::session::Session;
use autorust::tensor::{Ctx, Tensor};

fn data(n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| ((i % 29) as f32 - 14.0) * scale).collect()
}

/// Host (f64) reference for one attention row.
fn host_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bh: usize,
    n: usize,
    d: usize,
    row: usize,
) -> Vec<f32> {
    let base = bh * n * d;
    let qoff = base + row * d;
    let scale = 1.0 / (d as f64).sqrt();
    let mut scores = vec![0.0f64; n];
    let mut max = f64::NEG_INFINITY;
    for j in 0..n {
        let mut s = 0.0f64;
        for c in 0..d {
            s += q[qoff + c] as f64 * k[base + j * d + c] as f64;
        }
        s *= scale;
        scores[j] = s;
        max = max.max(s);
    }
    let mut sum = 0.0f64;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    let mut out = vec![0.0f32; d];
    for j in 0..n {
        let w = scores[j] / sum;
        for c in 0..d {
            out[c] += (w * v[base + j * d + c] as f64) as f32;
        }
    }
    out
}

fn run(batch: i64, heads: i64, n: i64, d: i64) {
    unsafe { std::env::set_var("DEFAULT_DEVICE", "RAYON") };
    let ctx = Ctx::new();
    let numel = (batch * heads * n * d) as usize;
    let qd = data(numel, 0.05);
    let kd = data(numel, 0.04);
    let vd = data(numel, 0.03);
    let q = Tensor::from_slice(&ctx, &qd, None, None).reshape([batch, heads, n, d]);
    let k = Tensor::from_slice(&ctx, &kd, None, None).reshape([batch, heads, n, d]);
    let v = Tensor::from_slice(&ctx, &vd, None, None).reshape([batch, heads, n, d]);
    let mut sess = Session::new();
    let o = q.scaled_dot_product_attention_sess(&k, &v, &mut sess, None, 0.0, false, false);
    let shapes = o.shape();
    let vals = o.to_list::<f32>(&mut sess);
    assert_eq!(vals.len() as i64, batch * heads * n * d, "shape {shapes:?}");
    assert!(vals.iter().all(|x| x.is_finite()));

    // Sampled rows against the host reference: a dropped reduction would
    // otherwise still produce finite values.
    let (n_, d_) = (n as usize, d as usize);
    let total_bh = (batch * heads) as usize;
    let stride = (total_bh / 4).max(1);
    let mut bh = 0usize;
    while bh < total_bh {
        for &row in &[0usize, 1, n_ / 2, n_ - 1] {
            let expect = host_row(&qd, &kd, &vd, bh, n_, d_, row);
            for c in 0..d_ {
                let got = vals[bh * n_ * d_ + row * d_ + c];
                let tol = 2e-4 * expect[c].abs().max(0.5);
                assert!(
                    (got - expect[c]).abs() <= tol,
                    "bh {bh} row {row} col {c}: got {got}, expect {}",
                    expect[c]
                );
            }
        }
        bh += stride;
    }
}

/// Batch 8 at 224 px: the graph that raised "attempting multiple stores".
#[test]
fn sdpa_split_batch8_201() {
    run(8, 6, 201, 64);
}

/// Batch 1 at 448 px: the graph that blew past 8 GB of RSS.
#[test]
fn sdpa_split_batch1_789() {
    run(1, 6, 789, 64);
}
