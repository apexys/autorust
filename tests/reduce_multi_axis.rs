//! Regression: a multi-axis reduce whose body is a broadcast product must not
//! be tiled as a GEMM on a reduce axis.
//!
//! The scheduler's matmul heuristic picked private operand ranges as the M/N
//! output axes. With a broadcast weight under a multi-axis reduce, one of those
//! "private" ranges can be a multiply-reduced range (extent 64 here), and
//! `apply_opt(LOCAL)` then fails the scheduler assertion
//! `TGERR: local is for globals`. Only output axes may be tiled; otherwise the
//! generic optimizer must handle the kernel.

use autorust::engine::session::Session;
use autorust::tensor::{Ctx, Tensor};

/// A backend whose renderer uses LOCAL/UPCAST tiling (the failing path).
fn gpu() -> Option<&'static str> {
    #[cfg(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    ))]
    if autorust::runtime::ops_cuda::available() {
        return Some("CUDA");
    }
    #[cfg(feature = "backend_vk")]
    if autorust::runtime::ops_vk::available() {
        return Some("VK");
    }
    #[cfg(feature = "backend_cl")]
    if autorust::runtime::ops_cl::available() {
        return Some("CL");
    }
    None
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7 + seed * 13) % 29) as f32) * 0.05 - 0.7)
        .collect()
}

#[test]
fn broadcast_weight_five_axis_reduce() {
    let Some(dev) = gpu() else {
        eprintln!("skipping: no device with LOCAL tiling");
        return;
    };
    let ctx = Ctx::new();
    let c_out = 8usize;
    let (oy, ox, c_in, kh, kw) = (8usize, 8usize, 4usize, 3usize, 3usize);
    let ad = values(oy * ox * c_in * kh * kw, 5);
    let wd = values(c_out * c_in * kh * kw, 6);
    let a = Tensor::from_slice(&ctx, &ad, None, Some(dev)).reshape([
        1,
        1,
        1,
        oy as i64,
        ox as i64,
        c_in as i64,
        kh as i64,
        kw as i64,
    ]);
    let a = a.expand([
        1,
        1,
        c_out as i64,
        oy as i64,
        ox as i64,
        c_in as i64,
        kh as i64,
        kw as i64,
    ]);
    let w = Tensor::from_slice(&ctx, &wd, None, Some(dev)).reshape([
        1,
        1,
        c_out as i64,
        1,
        1,
        c_in as i64,
        kh as i64,
        kw as i64,
    ]);
    let p = a.mul(&w);
    let s = p.sum(Some(&[3, 4, 5, 6, 7]), false, None);
    let mut sess = Session::new();
    let got = s.to_list::<f32>(&mut sess);
    assert_eq!(got.len(), c_out);

    let mut want = vec![0.0f64; c_out];
    for (co, slot) in want.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for y in 0..oy {
            for x in 0..ox {
                for ci in 0..c_in {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let ai = (((y * ox + x) * c_in + ci) * kh + ky) * kw + kx;
                            let wi = ((co * c_in + ci) * kh + ky) * kw + kx;
                            acc += ad[ai] as f64 * wd[wi] as f64;
                        }
                    }
                }
            }
        }
        *slot = acc;
    }
    for (co, (g, w)) in got.iter().zip(&want).enumerate() {
        let rel = ((*g as f64 - w).abs() / w.abs().max(1.0)) as f32;
        assert!(rel < 2e-4, "co {co}: got {g}, want {w} (rel {rel})");
    }
}
