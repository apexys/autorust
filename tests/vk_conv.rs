//! Vulkan `conv2d` parity against a host f64 reference (tralala #4).
//!
//! `conv2d` on VK disagreed with CUDA by ~1e-1 while matmul, 5-D `getitem`,
//! permute, `pool` and last-axis layernorm were exact. Padding is not the
//! cause (it fails with pad 0 too); this gate pins the 3x3 / stride-1 shape
//! used by tralala's ss decoder, the pad-0 variant, and the conv3d-as-slices
//! path (a 5-D `getitem` per depth slice, then `conv2d`).

#![cfg(feature = "backend_vk")]

use autorust::engine::session::Session;
use autorust::tensor::{Ctx, Ix, Tensor};

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7 + seed * 13) % 29) as f32) * 0.05 - 0.7)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn host_conv2d(
    x: &[f32],
    w: &[f32],
    c_in: usize,
    c_out: usize,
    h: usize,
    wd: usize,
    stride: usize,
    dil: usize,
    pad: usize,
) -> (Vec<f64>, usize, usize) {
    let kh = 3;
    let kw = 3;
    let oh = (h + 2 * pad - dil * (kh - 1) - 1) / stride + 1;
    let ow = (wd + 2 * pad - dil * (kw - 1) - 1) / stride + 1;
    let mut out = vec![0.0f64; c_out * oh * ow];
    for co in 0..c_out {
        for y in 0..oh {
            for xx in 0..ow {
                let mut acc = 0.0f64;
                for ci in 0..c_in {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let iy = (y * stride + ky * dil) as isize - pad as isize;
                            let ix = (xx * stride + kx * dil) as isize - pad as isize;
                            if iy < 0 || ix < 0 || iy >= h as isize || ix >= wd as isize {
                                continue;
                            }
                            let xv = x[ci * h * wd + iy as usize * wd + ix as usize] as f64;
                            let wv = w[co * c_in * kh * kw + ci * kh * kw + ky * kw + kx] as f64;
                            acc += xv * wv;
                        }
                    }
                }
                out[co * oh * ow + y * ow + xx] = acc;
            }
        }
    }
    (out, oh, ow)
}

fn max_rel(got: &[f32], want: &[f64]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(g, w)| ((*g as f64 - w).abs() / w.abs().max(1.0)) as f32)
        .fold(0.0f32, f32::max)
}

fn check_conv(stride: usize, dil: usize, pad: usize) {
    if !autorust::runtime::ops_vk::available() {
        return;
    }
    let ctx = Ctx::new();
    let (c_in, c_out, h, wd) = (4usize, 8usize, 8usize, 8usize);
    let xd = values(c_in * h * wd, 1);
    let wd_ = values(c_out * c_in * 9, 2);
    let x = Tensor::from_slice(&ctx, &xd, None, Some("VK")).reshape([
        1,
        c_in as i64,
        h as i64,
        wd as i64,
    ]);
    let w =
        Tensor::from_slice(&ctx, &wd_, None, Some("VK")).reshape([c_out as i64, c_in as i64, 3, 3]);
    let y = x.conv2d(
        &w,
        None,
        1,
        stride as i64,
        dil as i64,
        &[pad as i64, pad as i64],
        None,
    );
    let mut sess = Session::new();
    let got = y.to_list::<f32>(&mut sess);
    let (want, oh, ow) = host_conv2d(&xd, &wd_, c_in, c_out, h, wd, stride, dil, pad);
    assert_eq!(got.len(), want.len(), "shape {oh}x{ow}");
    let rel = max_rel(&got, &want);
    assert!(
        rel < 2e-4,
        "VK conv2d stride={stride} dil={dil} pad={pad}: max rel {rel}"
    );
}

#[test]
fn vk_conv2d_pad1() {
    check_conv(1, 1, 1);
}

#[test]
fn vk_conv2d_pad0() {
    check_conv(1, 1, 0);
}

#[test]
fn vk_conv2d_stride2() {
    check_conv(2, 1, 1);
}

#[test]
fn vk_conv2d_dilation2() {
    check_conv(1, 2, 2);
}

/// The conv3d path in tralala: a 5-D slice per depth, `conv2d`, then stack.
#[test]
fn vk_conv3d_slices() {
    if !autorust::runtime::ops_vk::available() {
        return;
    }
    let ctx = Ctx::new();
    let (dep, c_in, c_out, h, wd) = (2usize, 4usize, 3usize, 6usize, 6usize);
    let xd = values(dep * c_in * h * wd, 3);
    let wd_ = values(c_out * c_in * 9, 4);
    let x = Tensor::from_slice(&ctx, &xd, None, Some("VK")).reshape([
        1,
        dep as i64,
        c_in as i64,
        h as i64,
        wd as i64,
    ]);
    let w =
        Tensor::from_slice(&ctx, &wd_, None, Some("VK")).reshape([c_out as i64, c_in as i64, 3, 3]);
    let mut outs: Vec<Tensor> = Vec::new();
    for d in 0..dep {
        let slice = x.getitem(&[Ix::All, Ix::Index(d as i64), Ix::All, Ix::All, Ix::All]);
        outs.push(slice.conv2d(&w, None, 1, 1, 1, &[1, 1], None));
    }
    let y = if outs.len() == 1 {
        outs[0].clone()
    } else {
        outs[0].cat(&outs[1..], 0)
    };
    let mut sess = Session::new();
    let got = y.to_list::<f32>(&mut sess);
    let mut want: Vec<f64> = Vec::new();
    let mut oh = 0;
    for d in 0..dep {
        let xsd = &xd[d * c_in * h * wd..(d + 1) * c_in * h * wd];
        let (wv, oh_, _) = host_conv2d(xsd, &wd_, c_in, c_out, h, wd, 1, 1, 1);
        want.extend(wv);
        oh = oh_;
    }
    assert_eq!(got.len(), want.len(), "shape {oh}");
    let rel = max_rel(&got, &want);
    assert!(rel < 2e-4, "VK conv3d slices: max rel {rel}");
}

/// Direct gate for the renderer bug behind the conv failure: a reduce over
/// several axes of a windowed (pooled) view must carry its accumulator across
/// *all* reduce loops. The VK renderer only carried it in the innermost loop,
/// so every outer iteration restarted from zero and only the last
/// (channel, kernel-row) pair contributed.
#[test]
fn vk_multi_axis_window_reduce() {
    if !autorust::runtime::ops_vk::available() {
        return;
    }
    let ctx = Ctx::new();
    let (c, h, wd) = (3usize, 4usize, 4usize);
    let xd = values(c * h * wd, 5);
    let x =
        Tensor::from_slice(&ctx, &xd, None, Some("VK")).reshape([1, c as i64, h as i64, wd as i64]);
    let y = x
        .pad_constant(
            &[
                (None, None),
                (None, None),
                (Some(1), Some(1)),
                (Some(1), Some(1)),
            ],
            autorust::dtype::ConstVal::Float(0.0),
        )
        .pool(&[3, 3], 1, 1)
        .sum(Some(&[1, 2, 3]), false, None);
    let mut sess = Session::new();
    let got = y.to_list::<f32>(&mut sess);
    assert_eq!(
        got.len(),
        9,
        "sum over (c, y, x) leaves the 3x3 window axes"
    );
    let mut want = vec![0.0f64; 9];
    for (kh, kw) in [
        (0usize, 0usize),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
        (2, 0),
        (2, 1),
        (2, 2),
    ] {
        let mut acc = 0.0f64;
        for ci in 0..c {
            for iy in 0..h {
                for ix in 0..wd {
                    let sy = iy as isize + kh as isize - 1;
                    let sx = ix as isize + kw as isize - 1;
                    if sy < 0 || sx < 0 || sy >= h as isize || sx >= wd as isize {
                        continue;
                    }
                    acc += xd[ci * h * wd + sy as usize * wd + sx as usize] as f64;
                }
            }
        }
        want[kh * 3 + kw] = acc;
    }
    let rel = got
        .iter()
        .zip(&want)
        .map(|(g, w)| ((*g as f64 - w).abs() / w.abs().max(1.0)) as f32)
        .fold(0.0f32, f32::max);
    assert!(rel < 2e-4, "VK multi-axis window reduce: max rel {rel}");
}

/// Non-adjacent reduce axes on a plain tensor: the reduce loops are separate,
/// so the accumulator has to survive both.
#[test]
fn vk_non_adjacent_reduce_axes() {
    if !autorust::runtime::ops_vk::available() {
        return;
    }
    let ctx = Ctx::new();
    let (a, b, c) = (2usize, 3usize, 4usize);
    let d = 5usize;
    let xd = values(a * b * c * d, 7);
    let x = Tensor::from_slice(&ctx, &xd, None, Some("VK"))
        .reshape([a as i64, b as i64, c as i64, d as i64]);
    let y = x.sum(Some(&[0, 2]), false, None);
    let mut sess = Session::new();
    let got = y.to_list::<f32>(&mut sess);
    assert_eq!(got.len(), b * d);
    for j in 0..b {
        for l in 0..d {
            let mut want = 0.0f64;
            for i in 0..a {
                for k in 0..c {
                    want += xd[((i * b + j) * c + k) * d + l] as f64;
                }
            }
            let g = got[j * d + l] as f64;
            let rel = (g - want).abs() / want.abs().max(1.0);
            assert!(rel < 2e-4, "VK sum([0,2]) [{j},{l}]: got {g}, want {want}");
        }
    }
}
