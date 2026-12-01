//! FlashAttention — an op-level port of `extra/thunder/tiny/fa.py`.
//!
//! tinygrad's FA is a fused `@custom_kernel` over the `tk` warp DSL; the port
//! does not have that kernel machinery, so this is the **same algorithm** built
//! from `Tensor` ops: the FlashAttention/FA2 tiling (Q and KV blocks) with an
//! online (running) softmax, so the `N x N` score matrix is never materialized.
//! The result is numerically identical to
//! [`Tensor::scaled_dot_product_attention`](crate::tensor::Tensor::scaled_dot_product_attention)
//! (which this mirrors: `softmax(q·kᵀ/√d + mask)·v`), and backprop flows through
//! the ops, so it doubles as the FA backward gate.
//!
//! Differences from `fa.py` (documented, not behavioral for f32): the oracle
//! casts q/k/v to bf16 for the tensor cores and shards across devices; this port
//! accumulates in f32 and runs on one device. GQA is inferred from the head
//! counts (`H // H_KV`), exactly like `head_kv = head // GROUP_SIZE`.

use crate::dtype::{self, ConstVal};
use crate::tensor::{Ix, Tensor};
use crate::uop::ctx::UOpCtx;
use crate::uop::sint::SVal;

/// `Q_BLOCK_SIZE` / `KV_BLOCK_SIZE` (fa.py:11-12).
pub const Q_BLOCK_SIZE: i64 = 64;
/// Key/value tile size in the flash-attention loop (`fa.py:12`).
pub const KV_BLOCK_SIZE: i64 = 64;

/// Additive mask / running-max sentinel. A large *finite* negative (not `-inf`)
/// keeps fully-masked padded query rows finite (`0 * fin = 0` instead of
/// `0 * nan` in the backward), while masked logits still underflow to exactly
/// `exp(-1e30 - m) = 0`, so attended rows are unchanged.
const NEG: f64 = -1e30;

fn scalar(ctx: &mut UOpCtx, v: f64) -> Tensor {
    Tensor::full_const(&mut *ctx, &[] as &[i64], ConstVal::Float(v), None)
}

/// `flash_attention(xq, xk, xv, attn_mask=None, is_causal=False)`
/// (fa.py:26-28): tiled attention with the default block sizes.
pub fn flash_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
) -> Tensor {
    flash_attention_ctx(q, k, v, attn_mask, is_causal, &mut q.ctx().borrow_mut())
}

#[doc(hidden)]
pub fn flash_attention_ctx(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    ctx: &mut UOpCtx,
) -> Tensor {
    flash_attention_blocks_ctx(
        q,
        k,
        v,
        attn_mask,
        is_causal,
        Q_BLOCK_SIZE,
        KV_BLOCK_SIZE,
        ctx,
    )
}

/// The tiled implementation with explicit block sizes (used by the tests to
/// force many small blocks). `q`/`k`/`v` are `(B, H, N, D)` (or `(H, N, D)`);
/// `k`/`v` may have fewer heads than `q` (GQA). Blocks tile the sequence; the
/// final Q/KV block takes the remainder (no padding), so there is no padded
/// region to mask.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_blocks(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    bq: i64,
    bk: i64,
) -> Tensor {
    flash_attention_blocks_ctx(
        q,
        k,
        v,
        attn_mask,
        is_causal,
        bq,
        bk,
        &mut q.ctx().borrow_mut(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)] // signature mirrors the tinygrad oracle
pub fn flash_attention_blocks_ctx(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    bq: i64,
    bk: i64,
    ctx: &mut UOpCtx,
) -> Tensor {
    assert!(bq > 0 && bk > 0, "TGERR: block sizes must be positive");
    let promoted = q.shape_ctx(ctx).len() == 3;
    let (q, k, v) = if promoted {
        (
            q.unsqueeze_ctx(ctx, 0),
            k.unsqueeze_ctx(ctx, 0),
            v.unsqueeze_ctx(ctx, 0),
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let qs: Vec<SVal> = q.shape_ctx(ctx).into_vec();
    let (bs, hq) = (
        qs[0].clone().as_i64().unwrap_or(0),
        qs[1].clone().as_i64().unwrap_or(0),
    );
    let nq = qs[2].clone().as_i64().unwrap_or(0);
    let d = qs[3].clone().as_i64().unwrap_or(0);
    let ks: Vec<SVal> = k.shape_ctx(ctx).into_vec();
    let hkv = ks[1].clone().as_i64().unwrap_or(0);
    let nk = ks[2].clone().as_i64().unwrap_or(0);
    assert!(
        hkv > 0 && hq % hkv == 0,
        "TGERR: q heads ({hq}) must be a multiple of kv heads ({hkv})"
    );
    let group = hq / hkv;
    let (k, v) = if group > 1 {
        (
            k.repeat_interleave_ctx(ctx, group, Some(1)),
            v.repeat_interleave_ctx(ctx, group, Some(1)),
        )
    } else {
        (k, v)
    };

    // Combined additive mask on the (nq, nk) grid: 0 where attended, `NEG` where
    // not. Causal is the lower-triangular `j <= i` mask.
    let ninf = scalar(ctx, NEG);
    let zero = scalar(ctx, 0.0);
    let mut mask: Option<Tensor> = None;
    if is_causal {
        let rows = Tensor::arange(
            &mut *ctx,
            0.0,
            Some(nq as f64),
            1.0,
            Some(dtype::default_int()),
        )
        .reshape_ctx(ctx, [nq, 1]);
        let cols = Tensor::arange(
            &mut *ctx,
            0.0,
            Some(nk as f64),
            1.0,
            Some(dtype::default_int()),
        )
        .reshape_ctx(ctx, [1, nk]);
        mask = Some(cols.gt_ctx(ctx, &rows).where__ctx(ctx, &ninf, &zero));
    }
    if let Some(am) = attn_mask {
        let am = if am.dtype_ctx(ctx) == dtype::BOOL {
            am.where__ctx(ctx, &zero, &ninf)
        } else {
            am.clone()
        };
        mask = Some(match mask {
            None => am,
            Some(m) => m.add_ctx(ctx, &am),
        });
    }

    let scale = scalar(ctx, 1.0 / (d as f64).sqrt());
    let mut outs: Vec<Tensor> = Vec::new();
    for &(i0, i1) in &block_bounds(nq, bq) {
        let qb = i1 - i0;
        let qi = q.getitem_ctx(
            ctx,
            &[Ix::Ellipsis, Ix::slice(Some(i0), Some(i1), 1), Ix::All],
        );
        let ms = vec![
            SVal::I(bs as i128),
            SVal::I(hq as i128),
            SVal::I(qb as i128),
        ];
        let mut m = Tensor::full_const(&mut *ctx, ms.clone(), ConstVal::Float(NEG), None);
        let mut l = Tensor::full_const(&mut *ctx, ms.clone(), ConstVal::Float(0.0), None);
        let mut acc = Tensor::full_const(
            &mut *ctx,
            vec![
                SVal::I(bs as i128),
                SVal::I(hq as i128),
                SVal::I(qb as i128),
                SVal::I(d as i128),
            ],
            ConstVal::Float(0.0),
            None,
        );
        for &(j0, j1) in &block_bounds(nk, bk) {
            let kj = k.getitem_ctx(
                ctx,
                &[Ix::Ellipsis, Ix::slice(Some(j0), Some(j1), 1), Ix::All],
            );
            let vj = v.getitem_ctx(
                ctx,
                &[Ix::Ellipsis, Ix::slice(Some(j0), Some(j1), 1), Ix::All],
            );
            let kjt = kj.transpose_ctx(ctx, -2, -1);
            let mut s = qi.matmul_ctx(ctx, &kjt).mul_ctx(ctx, &scale); // (B, H, qb, kb)
            if let Some(mk) = &mask {
                let mb = mk.getitem_ctx(
                    ctx,
                    &[
                        Ix::Ellipsis,
                        Ix::slice(Some(i0), Some(i1), 1),
                        Ix::slice(Some(j0), Some(j1), 1),
                    ],
                );
                s = s.add_ctx(ctx, &mb);
            }
            let slast = s.shape_ctx(ctx).len() - 1;
            let row_max = s.max_ctx(ctx, Some(&[slast]), false);
            let m_new = m.maximum_ctx(ctx, &row_max);
            let alpha = m.sub_ctx(ctx, &m_new).exp_ctx(ctx);
            let mcol = m_new.unsqueeze_ctx(ctx, -1);
            let p = s.sub_ctx(ctx, &mcol).exp_ctx(ctx);
            let psum = p.sum_ctx(ctx, Some(&[slast]), false, None);
            let alpha_col = alpha.unsqueeze_ctx(ctx, -1);
            let l_new = l.mul_ctx(ctx, &alpha).add_ctx(ctx, &psum);
            let pv = p.matmul_ctx(ctx, &vj);
            let acc_new = acc.mul_ctx(ctx, &alpha_col).add_ctx(ctx, &pv);
            m = m_new;
            l = l_new;
            acc = acc_new;
        }
        let lr = l.reciprocal_ctx(ctx).unsqueeze_ctx(ctx, -1);
        outs.push(acc.mul_ctx(ctx, &lr));
    }

    let out = if outs.len() == 1 {
        outs.pop().unwrap()
    } else {
        let first = outs.remove(0);
        first.cat_ctx(ctx, &outs, 2)
    };
    if promoted {
        out.getitem_ctx(ctx, &[Ix::Index(0)])
    } else {
        out
    }
}

/// `(start, end)` for consecutive blocks of size `b` covering `0..n`; the last
/// block holds the remainder.
fn block_bounds(n: i64, b: i64) -> Vec<(i64, i64)> {
    let mut v = Vec::new();
    let mut s = 0;
    while s < n {
        let e = (s + b).min(n);
        v.push((s, e));
        s = e;
    }
    v
}

/// Fused CUDA attention through the hand-written FA2 kernel.
///
/// Returns `None` when the backend, dtype or shape is not covered (the caller
/// then falls back to [`Tensor::scaled_dot_product_attention`]).
///
/// Handles causal masking, an additive f32 `[n, n]` mask, and GQA (K/V with
/// fewer heads than Q) in all three CUDA kernels. Anything else (a bool or
/// broadcast mask, dropout, another dtype, an unsupported shape) returns
/// `None`, and the caller falls back to SDPA.
///
/// Kernel choice on `sm_80+` with tensor cores enabled: bf16 tensors use
/// `runtime::cuda_flash_bf16`, f32 tensors the TF32 kernel
/// `runtime::cuda_flash_tc`; otherwise the scalar f32 kernel
/// `runtime::cuda_flash` runs. All compute the same math. (The CUDA modules
/// are feature- and target-gated, so these are code spans rather than links.)
///
/// The launch is captured by the session in its exact position between the q/k/v
/// projections and the output projection, so a JIT replay reproduces the same
/// order.
pub fn fused_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sess: &mut crate::engine::session::Session,
) -> Option<Tensor> {
    fused_attention_ex(q, k, v, None, false, false, false, sess)
}

/// [`fused_attention`] with an explicit [`AttentionKind`]: `Sage` selects the
/// quantized QKᵀ kernel when the device can run it.
pub fn fused_attention_kind(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kind: AttentionKind,
    sess: &mut crate::engine::session::Session,
) -> Option<Tensor> {
    fused_attention_ex(
        q,
        k,
        v,
        None,
        false,
        false,
        kind == AttentionKind::Sage,
        sess,
    )
}

/// One-time notice when `sage` was requested but cannot run here.
fn note_sage_unsupported() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "[attention] sage: quantized attention needs CUDA sm_80+ tensor cores \
             (FP8 needs sm_89): using the exact kernel"
        )
    });
}

/// [`fused_attention`] with the full option set.
#[allow(clippy::too_many_arguments)]
// With no fused backend compiled in every branch returns `None` before the
// launch is built, so the arguments and the trailing statement go unused.
#[cfg_attr(
    not(any(
        all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ),
        feature = "backend_cl",
        all(feature = "backend_metal", target_os = "macos")
    )),
    allow(unused_variables, unused_mut, unreachable_code)
)]
pub fn fused_attention_ex(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    enable_gqa: bool,
    quantized: bool,
    sess: &mut crate::engine::session::Session,
) -> Option<Tensor> {
    let qdims = q.shape();
    let qdims = qdims.as_slice();
    if qdims.len() != 4 {
        return None;
    }
    let i = |x: &SVal| x.clone().as_i64().unwrap_or(0);
    let (b, h, n, d) = (i(&qdims[0]), i(&qdims[1]), i(&qdims[2]), i(&qdims[3]));
    let kdims = k.shape();
    let vdims = v.shape();
    if kdims.len() != 4 || vdims.len() != 4 {
        return None;
    }
    let (hk, nk, dk) = (i(&kdims[1]), i(&kdims[2]), i(&kdims[3]));
    let (hv, nv, dv) = (i(&vdims[1]), i(&vdims[2]), i(&vdims[3]));
    if nk != n || nv != n || dk != d || dv != d || hk != hv {
        return None;
    }
    if enable_gqa {
        if hk <= 0 || h % hk != 0 {
            return None;
        }
    } else if hk != h {
        return None;
    }
    let dt = q.dtype();
    if dt != dtype::FLOAT32 && dt != dtype::BFLOAT16 {
        return None;
    }
    if k.dtype() != dt || v.dtype() != dt {
        return None;
    }
    // The fused kernels take a dense additive f32 `[n, n]` mask. Anything
    // broadcast/bool/4-D goes through SDPA.
    if let Some(m) = attn_mask {
        let ms = m.shape();
        if m.dtype() != dtype::FLOAT32 || ms.len() != 2 || i(&ms[0]) != n || i(&ms[1]) != n {
            return None;
        }
    }
    let settings = q.ctx().borrow().settings.clone();
    // Only the CUDA fused kernels read `Settings`; without them (macOS, or a
    // CPU-only build) the clone is intentionally unused.
    #[cfg(not(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    )))]
    let _ = &settings;
    let dev = q.device().unwrap_or_default();
    let cuda_dev = dev.starts_with("CUDA");
    #[cfg(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    ))]
    let sage = quantized
        && cuda_dev
        && dt == dtype::FLOAT32
        && crate::runtime::cuda_flash_sage::supported(n, d, &settings);
    #[cfg(not(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    )))]
    let sage = false;
    if quantized && !sage {
        note_sage_unsupported();
    }
    #[cfg(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    ))]
    let bf16 = cuda_dev
        && dt == dtype::BFLOAT16
        && crate::runtime::cuda_flash_bf16::supported(n, d, &settings);
    #[cfg(not(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    )))]
    let bf16 = false;
    #[cfg(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    ))]
    let tc = cuda_dev
        && dt == dtype::FLOAT32
        && crate::runtime::cuda_flash_tc::supported(n, d, &settings);
    #[cfg(not(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    )))]
    let tc = false;
    #[cfg(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    ))]
    let cuda = cuda_dev && dt == dtype::FLOAT32 && crate::runtime::cuda_flash::supports(n, d);
    #[cfg(not(all(
        feature = "backend_cuda",
        any(target_os = "linux", target_os = "windows")
    )))]
    let cuda = false;
    #[cfg(feature = "backend_cl")]
    let cl = dev.starts_with("CL")
        && dt == dtype::FLOAT32
        && crate::runtime::cl_flash::supports(n, d)
        && crate::runtime::cl_flash::device_supports(&crate::runtime::device::device(&dev), n);
    #[cfg(not(feature = "backend_cl"))]
    let cl = false;
    #[cfg(all(feature = "backend_metal", target_os = "macos"))]
    let metal = dev.starts_with("METAL")
        && dt == dtype::FLOAT32
        && crate::runtime::metal_flash::supports(n, d);
    #[cfg(not(all(feature = "backend_metal", target_os = "macos")))]
    let metal = false;
    if !sage && !bf16 && !tc && !cuda && !cl && !metal {
        return None;
    }
    if sage {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        crate::runtime::cuda_flash_sage::note_selected();
    } else if bf16 {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        crate::runtime::cuda_flash_bf16::note_selected();
    } else if tc {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        crate::runtime::cuda_flash_tc::note_selected();
    } else if cuda_dev {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        crate::runtime::cuda_flash::note_scalar_selected(&settings);
    }

    // `contiguous()` is a no-op for the usual dense mask and gives the kernel a
    // known `[n, n]` layout otherwise.
    let mask_tensor = attn_mask.map(|m| m.contiguous());
    {
        let mut c = q.ctx().borrow_mut();
        // Co-realize q/k/v in one schedule: they share the projection input, so
        // realizing them one at a time would recompute the whole prefix graph
        // once per projection.
        let mut ts: Vec<&Tensor> = vec![q, k, v];
        if let Some(m) = &mask_tensor {
            ts.push(m);
        }
        Tensor::realize_many(&mut c, sess, ts);
    }
    let ctx = q.ctx().clone();
    let out = if bf16 {
        Tensor::from_slice(
            &ctx,
            &vec![0.0f32; (b * h * n * d) as usize],
            Some(dtype::BFLOAT16),
            Some(&dev),
        )
    } else {
        Tensor::from_slice(
            &ctx,
            &vec![0.0f32; (b * h * n * d) as usize],
            None,
            Some(&dev),
        )
    }
    .reshape([b, h, n, d])
    .to_param();
    {
        let mut c = ctx.borrow_mut();
        out.realize_device_ctx(&mut c, sess);
    }
    let out_buf = out.realized_buffer()?;
    let mask_buf = match &mask_tensor {
        Some(m) => m.realized_buffer()?,
        None => out_buf.clone(),
    };
    let bufs = vec![
        q.realized_buffer()?,
        k.realized_buffer()?,
        v.realized_buffer()?,
        out_buf,
        mask_buf,
    ];
    let has_mask = attn_mask.is_some();
    let mut call: crate::engine::session::HostCall = if sage {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        {
            crate::runtime::cuda_flash_sage::host_call(
                bufs,
                b,
                h,
                n,
                crate::runtime::cuda_flash_sage::Options {
                    causal: is_causal,
                    has_mask,
                    h_kv: hk,
                    fp8: crate::runtime::cuda_flash_sage::fp8_available(),
                },
            )
        }
        #[cfg(not(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        )))]
        {
            return None;
        }
    } else if bf16 {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        {
            crate::runtime::cuda_flash_bf16::host_call(
                bufs,
                b,
                h,
                n,
                crate::runtime::cuda_flash_bf16::Options {
                    causal: is_causal,
                    has_mask,
                    h_kv: hk,
                    async_pipeline: settings.async_pipeline,
                },
            )
        }
        #[cfg(not(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        )))]
        {
            return None;
        }
    } else if tc {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        {
            crate::runtime::cuda_flash_tc::host_call(
                bufs,
                b,
                h,
                n,
                d,
                crate::runtime::cuda_flash_tc::Options {
                    causal: is_causal,
                    has_mask,
                    h_kv: hk,
                    // The TF32 kernel keeps synchronous staging: `cp.async`
                    // measured neutral-to-worse there (the copy cannot round to
                    // TF32, and the doubled shared halves occupancy). `run_ex`
                    // can still force it.
                    async_pipeline: false,
                },
            )
        }
        #[cfg(not(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        )))]
        {
            return None;
        }
    } else if cuda {
        #[cfg(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        ))]
        {
            crate::runtime::cuda_flash::host_call(
                bufs,
                b,
                h,
                n,
                d,
                crate::runtime::cuda_flash::Options {
                    causal: is_causal,
                    has_mask,
                    h_kv: hk,
                },
            )
        }
        #[cfg(not(all(
            feature = "backend_cuda",
            any(target_os = "linux", target_os = "windows")
        )))]
        {
            return None;
        }
    } else if metal {
        #[cfg(all(feature = "backend_metal", target_os = "macos"))]
        {
            crate::runtime::metal_flash::host_call(
                bufs,
                b,
                h,
                n,
                crate::runtime::metal_flash::Options {
                    causal: is_causal,
                    has_mask,
                    h_kv: hk,
                },
            )
        }
        #[cfg(not(all(feature = "backend_metal", target_os = "macos")))]
        {
            return None;
        }
    } else {
        #[cfg(feature = "backend_cl")]
        {
            crate::runtime::cl_flash::host_call(
                bufs,
                b,
                h,
                n,
                crate::runtime::cl_flash::Options {
                    causal: is_causal,
                    has_mask,
                    h_kv: hk,
                },
            )
        }
        #[cfg(not(feature = "backend_cl"))]
        {
            return None;
        }
    };
    // The hand-written kernel descriptors carry their backend's base name;
    // a tensor on `CL:1`/`CUDA:1` must launch on that exact device.
    call.device = crate::runtime::device::canonicalize_device_name(&dev);
    // Record the launch for replay *and* run it now: the capture pass executes
    // the graph, so the consumers that follow need the value.
    sess.capture_host(call.clone());
    call.exec();
    Some(out)
}

/// Selectable attention implementation (`AUTORUST_ATTN`).
///
/// Mirrors the `FA=1` switch on `models::transformer`, but as a first-class
/// choice so quantized variants can be added without touching call sites.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AttentionKind {
    /// Generated `softmax(q·kᵀ)v` (the reference path).
    Sdpa,
    /// Fused FA2 hand-written kernel (`runtime::cuda_flash` / `cl_flash`).
    Flash,
    /// SageAttention-style quantized attention. Not implemented yet: selecting
    /// it currently runs [`AttentionKind::Flash`] and says so once.
    Sage,
}

impl AttentionKind {
    /// `AUTORUST_ATTN=sdpa|flash|sage` (default `flash`).
    pub fn from_env() -> AttentionKind {
        crate::settings::global().attention
    }

    /// The kind configured on a context.
    pub fn from_settings(s: &crate::settings::Settings) -> AttentionKind {
        s.attention
    }

    /// Name for logging.
    pub fn name(self) -> &'static str {
        match self {
            AttentionKind::Sdpa => "sdpa",
            AttentionKind::Flash => "flash",
            AttentionKind::Sage => "sage",
        }
    }

    /// The kind actually used by the reference/fused selection.
    ///
    /// `Sage` now has a real kernel (`runtime::cuda_flash_sage`); when the
    /// device cannot run it the dispatcher prints a one-time notice and uses
    /// the exact fused path, so this is the identity.
    pub fn effective(self) -> AttentionKind {
        self
    }
}

// ---------------------------------------------------------------------------
// Fused training path (forward with saved statistics + dQ/dK/dV)
// ---------------------------------------------------------------------------

/// `(b, h, n, d, h_kv)` for a supported 4-D attention triple, or `None`.
#[cfg(all(
    feature = "backend_cuda",
    any(target_os = "linux", target_os = "windows")
))]
fn train_shape(q: &Tensor, k: &Tensor, v: &Tensor) -> Option<(i64, i64, i64, i64, i64)> {
    let i = |x: &crate::uop::sint::SVal| x.clone().as_i64().unwrap_or(0);
    let qs = q.shape();
    let ks = k.shape();
    let vs = v.shape();
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
        return None;
    }
    let (b, h, n, d) = (i(&qs[0]), i(&qs[1]), i(&qs[2]), i(&qs[3]));
    let (hk, nk, dk) = (i(&ks[1]), i(&ks[2]), i(&ks[3]));
    let (hv, nv, dv) = (i(&vs[1]), i(&vs[2]), i(&vs[3]));
    if nk != n || nv != n || dk != d || dv != d || hk != hv || hk <= 0 || h % hk != 0 {
        return None;
    }
    Some((b, h, n, d, hk))
}

/// Fused FA2 forward for training: returns `(O, LSE)`.
///
/// `LSE` is the `[b*h, n]` log-sum-exp of each query row, which the backward
/// needs to recompute `p = exp(s - lse)` without materializing the score
/// matrix. This is the forward half of the fused training path; it is not
/// wired into autograd (see `PERFORMANCE_OPTIMIZATIONS.md` item A1), so callers that
/// want gradients use [`fused_attention_backward`] explicitly.
///
/// Returns `None` (caller keeps the graph path) unless the device is CUDA, the
/// dtype is f32, `d == 64`, and the mask is a dense additive f32 `[n, n]`.
#[cfg(all(
    feature = "backend_cuda",
    any(target_os = "linux", target_os = "windows")
))]
pub fn fused_attention_train(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    sess: &mut crate::engine::session::Session,
) -> Option<(Tensor, Tensor)> {
    let (b, h, n, d, hk) = train_shape(q, k, v)?;
    if !crate::runtime::cuda_flash_train::supports(n, d) {
        return None;
    }
    let dev = q.device().unwrap_or_default();
    if !dev.starts_with("CUDA") || q.dtype() != dtype::FLOAT32 {
        return None;
    }
    if k.dtype() != dtype::FLOAT32 || v.dtype() != dtype::FLOAT32 {
        return None;
    }
    if let Some(m) = attn_mask {
        let ms = m.shape();
        let sv = |x: &crate::uop::sint::SVal| x.clone().as_i64().unwrap_or(-1);
        if m.dtype() != dtype::FLOAT32 || ms.len() != 2 || sv(&ms[0]) != n || sv(&ms[1]) != n {
            return None;
        }
    }
    let mask = attn_mask.map(|m| m.contiguous());
    {
        let mut c = q.ctx().borrow_mut();
        let mut ts: Vec<&Tensor> = vec![q, k, v];
        if let Some(m) = &mask {
            ts.push(m);
        }
        Tensor::realize_many(&mut c, sess, ts);
    }
    let ctx = q.ctx().clone();
    let (o, lse) = {
        let mut c = ctx.borrow_mut();
        let o = Tensor::zeros_param(&mut *c, [b, h, n, d], Some(dtype::FLOAT32), Some(&dev));
        let lse = Tensor::zeros_param(&mut *c, [b * h, n], Some(dtype::FLOAT32), Some(&dev));
        o.realize_device_ctx(&mut c, sess);
        lse.realize_device_ctx(&mut c, sess);
        (o, lse)
    };
    let dev_c = crate::runtime::device::device(&dev);
    let qb = q.realized_buffer()?.get_buf(&dev_c);
    let kb = k.realized_buffer()?.get_buf(&dev_c);
    let vb = v.realized_buffer()?.get_buf(&dev_c);
    let ob = o.realized_buffer()?.get_buf(&dev_c);
    let lb = lse.realized_buffer()?.get_buf(&dev_c);
    let mb = mask
        .as_ref()
        .and_then(|m| m.realized_buffer())
        .map(|m| m.get_buf(&dev_c));
    crate::runtime::cuda_flash_train::run_fwd(
        &dev_c,
        &qb,
        &kb,
        &vb,
        &ob,
        &lb,
        mb.as_ref(),
        b,
        h,
        n,
        crate::runtime::cuda_flash_train::Options {
            causal: is_causal,
            has_mask: mask.is_some(),
            h_kv: hk,
        },
    );
    Some((o, lse))
}

/// Fused FA2 backward: returns `(dQ, dK, dV)` from `O`, `LSE` and `dO`.
///
/// `q`/`k`/`v`/`o`/`dout` must be realized contiguous CUDA f32 tensors in the
/// same `[b, h, n, 64]` layout the forward used, and `lse` must be the forward's
/// `[b*h, n]` output. `dK`/`dV` have `h_kv` heads (GQA accumulates the group).
#[cfg(all(
    feature = "backend_cuda",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(clippy::too_many_arguments)]
pub fn fused_attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o: &Tensor,
    lse: &Tensor,
    dout: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    sess: &mut crate::engine::session::Session,
) -> Option<(Tensor, Tensor, Tensor)> {
    let (b, h, n, d, hk) = train_shape(q, k, v)?;
    if !crate::runtime::cuda_flash_train::supports(n, d) {
        return None;
    }
    let dev = q.device().unwrap_or_default();
    if !dev.starts_with("CUDA") {
        return None;
    }
    let ds = dout.shape();
    let sd = |x: &crate::uop::sint::SVal| x.clone().as_i64().unwrap_or(-1);
    if dout.dtype() != dtype::FLOAT32
        || ds.len() != 4
        || sd(&ds[0]) != b
        || sd(&ds[1]) != h
        || sd(&ds[2]) != n
        || sd(&ds[3]) != d
    {
        return None;
    }
    let mask = attn_mask.map(|m| m.contiguous());
    {
        let mut c = q.ctx().borrow_mut();
        let mut ts: Vec<&Tensor> = vec![q, k, v, o, lse, dout];
        if let Some(m) = &mask {
            ts.push(m);
        }
        Tensor::realize_many(&mut c, sess, ts);
    }
    let ctx = q.ctx().clone();
    let (drow, dq, dk, dv) = {
        let mut c = ctx.borrow_mut();
        let drow = Tensor::zeros_param(&mut *c, [b * h, n], Some(dtype::FLOAT32), Some(&dev));
        let dq = Tensor::zeros_param(&mut *c, [b, h, n, d], Some(dtype::FLOAT32), Some(&dev));
        let dk = Tensor::zeros_param(&mut *c, [b, hk, n, d], Some(dtype::FLOAT32), Some(&dev));
        let dv = Tensor::zeros_param(&mut *c, [b, hk, n, d], Some(dtype::FLOAT32), Some(&dev));
        for t in [&drow, &dq, &dk, &dv] {
            t.realize_device_ctx(&mut c, sess);
        }
        (drow, dq, dk, dv)
    };
    let dev_c = crate::runtime::device::device(&dev);
    let qb = q.realized_buffer()?.get_buf(&dev_c);
    let kb = k.realized_buffer()?.get_buf(&dev_c);
    let vb = v.realized_buffer()?.get_buf(&dev_c);
    let ob = o.realized_buffer()?.get_buf(&dev_c);
    let lb = lse.realized_buffer()?.get_buf(&dev_c);
    let dob = dout.realized_buffer()?.get_buf(&dev_c);
    let drb = drow.realized_buffer()?.get_buf(&dev_c);
    let dqb = dq.realized_buffer()?.get_buf(&dev_c);
    let dkb = dk.realized_buffer()?.get_buf(&dev_c);
    let dvb = dv.realized_buffer()?.get_buf(&dev_c);
    let mb = mask
        .as_ref()
        .and_then(|m| m.realized_buffer())
        .map(|m| m.get_buf(&dev_c));
    let opts = crate::runtime::cuda_flash_train::Options {
        causal: is_causal,
        has_mask: mask.is_some(),
        h_kv: hk,
    };
    crate::runtime::cuda_flash_train::run_prep(&dev_c, &ob, &dob, &drb, b, h, n);
    crate::runtime::cuda_flash_train::run_dq(
        &dev_c,
        &qb,
        &kb,
        &vb,
        &dob,
        &lb,
        &drb,
        mb.as_ref(),
        &dqb,
        b,
        h,
        n,
        opts,
    );
    crate::runtime::cuda_flash_train::run_dkv(
        &dev_c,
        &qb,
        &kb,
        &vb,
        &dob,
        &lb,
        &drb,
        mb.as_ref(),
        &dkb,
        &dvb,
        b,
        h,
        n,
        opts,
    );
    Some((dq, dk, dv))
}
