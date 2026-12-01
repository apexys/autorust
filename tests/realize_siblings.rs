//! Regressions reported while implementing tralala: realizing one output of a
//! shared lazy graph must not corrupt another output.
//!
//! The first read realizes a graph that shares nodes with the second output.
//! Whatever the first schedule does to those shared nodes (buffer leaves,
//! in-place updates) must leave the second output's graph intact.

use autorust::engine::session::Session;
use autorust::tensor::{Ctx, Tensor};

fn x64(ctx: &Ctx, scale: f32) -> Tensor {
    let data: Vec<f32> = (0..64).map(|i| i as f32 * scale).collect();
    Tensor::from_slice(ctx, &data, None, None).reshape([1, 4, 4, 4])
}

/// Two outputs sharing one internal node.
#[test]
fn shared_internal_sibling_outputs() {
    let ctx = Ctx::new();
    let x = x64(&ctx, 1.0);
    let h = x.mul(2.0).add(&x); // shared internal
    let y1 = h.mul(3.0).add(&h); // output 1 = 4h
    let y2 = h.mul(5.0).sub(&h).add(&h); // output 2 = 5h
    let mut s = Session::new();
    let a = y1.to_list::<f32>(&mut s);
    let b = y2.to_list::<f32>(&mut s);
    // Re-read both: the first read must not have changed either graph.
    let c = y1.to_list::<f32>(&mut s);
    let d = y2.to_list::<f32>(&mut s);
    assert_eq!(a, c, "y1 changed after reading the sibling");
    assert_eq!(b, d, "y2 changed after reading the sibling");
    for (i, &v) in a.iter().enumerate() {
        assert!((v - i as f32 * 12.0).abs() < 1e-4, "y1[{i}]={v}");
        assert!((b[i] - i as f32 * 15.0).abs() < 1e-4, "y2[{i}]={}", b[i]);
    }
}

/// Two branches over the same contiguous copy and the same conv weights: the
/// shape that broke the model (`SwinL::forward_n`'s multi-scale outputs).
#[test]
fn shared_contiguous_two_branches() {
    let ctx = Ctx::new();
    let x = {
        let data: Vec<f32> = (0..256).map(|i| i as f32 * 0.01).collect();
        Tensor::from_slice(&ctx, &data, None, None).reshape([1, 4, 8, 8])
    };
    let w = {
        let data: Vec<f32> = (0..64).map(|i| ((i % 7) as f32) * 0.1 - 0.2).collect();
        Tensor::from_slice(&ctx, &data, None, None).reshape([16, 4, 1, 1])
    };
    let c0 = x.contiguous();
    let c1 = x.contiguous();
    let y1 = c0.conv2d(&w, None, 1, 1, 1, &[0, 0], None);
    let mut t = c1.conv2d(&w, None, 1, 1, 1, &[0, 0], None);
    for _ in 0..6 {
        t = t
            .relu()
            .add(c1.conv2d(&w, None, 1, 1, 1, &[0, 0], None))
            .mul(0.5);
    }
    let y2 = t;
    let mut s = Session::new();
    let a = y1.to_list::<f32>(&mut s);
    let _b = y2.to_list::<f32>(&mut s);
    let c = y1.to_list_fresh::<f32>();
    let max = a
        .iter()
        .zip(&c)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(max < 1e-5, "y1 changed after sibling read: {max}");
}

/// Building a sibling must not rewrite the already-built output's graph.
#[test]
fn graph_signature_stable() {
    fn sig_graph(
        ctx: &autorust::uop::ctx::UOpCtx,
        root: &autorust::uop::graph::UopId,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        fn go(
            ctx: &autorust::uop::ctx::UOpCtx,
            u: &autorust::uop::graph::UopId,
            seen: &mut std::collections::HashSet<u32>,
            out: &mut Vec<String>,
        ) {
            if !seen.insert(u.id()) {
                return;
            }
            for s in ctx.srcs(u) {
                go(ctx, s, seen, out);
            }
            out.push(format!(
                "{:?} {:?} {:?}",
                ctx.op_of(u),
                ctx.dt_of(u),
                ctx.arg_of(u)
            ));
        }
        go(ctx, root, &mut seen, &mut out);
        out
    }

    let ctx = Ctx::new();
    let x = {
        let data: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        Tensor::from_slice(&ctx, &data, None, None).reshape([1, 4, 4, 4])
    };
    let w = {
        let data: Vec<f32> = (0..64).map(|i| ((i % 7) as f32) * 0.1 - 0.2).collect();
        Tensor::from_slice(&ctx, &data, None, None).reshape([16, 4, 1, 1])
    };
    let c = x.contiguous();
    let y1 = c.conv2d(&w, None, 1, 1, 1, &[0, 0], None).mul(2.0);
    let g1 = {
        let b = ctx.borrow();
        sig_graph(&b, &y1.uop())
    };
    let q = c.reshape([1, 16, 2, 2]);
    let _y2 = q.mul(3.0).add(&x);
    let g2 = {
        let b = ctx.borrow();
        sig_graph(&b, &y1.uop())
    };
    assert_eq!(g1, g2, "building a sibling changed y1's graph");
}

/// A `contiguous()` copy must not clobber the non-contiguous source.
#[test]
fn contiguous_does_not_clobber_noncontiguous_source() {
    let ctx = Ctx::new();
    let x = Tensor::from_slice(&ctx, &[1., 2., 3., 4., 5., 6.], None, None)
        .reshape([1, 2, 3])
        .permute(&[0, 2, 1]);
    let c = x.contiguous();
    let s = x.mul(2.0);
    let mut sess = Session::new();
    let cv = c.to_list::<f32>(&mut sess);
    let sv = s.to_list::<f32>(&mut sess);
    assert_eq!(cv, vec![1., 4., 2., 5., 3., 6.]);
    assert_eq!(sv, vec![2., 8., 4., 10., 6., 12.]);
}

/// `Tensor::to_list_many` co-realizes several outputs in one schedule and
/// decodes each; the values must match the per-output contract (and be stable
/// across a second call).
#[test]
fn to_list_many_co_realizes_outputs() {
    let ctx = Ctx::new();
    let x = x64(&ctx, 1.0);
    let h = x.mul(2.0).add(&x);
    let y1 = h.mul(3.0).add(&h); // 12x
    let y2 = h.mul(5.0).sub(&h).add(&h); // 15x
    let mut s = Session::new();
    let both = Tensor::to_list_many::<f32>(&[&y1, &y2], &mut s);
    assert_eq!(both.len(), 2);
    for (i, &v) in both[0].iter().enumerate() {
        assert!((v - i as f32 * 12.0).abs() < 1e-4, "y1[{i}]={v}");
        assert!(
            (both[1][i] - i as f32 * 15.0).abs() < 1e-4,
            "y2[{i}]={}",
            both[1][i]
        );
    }
    let again = Tensor::to_list_many::<f32>(&[&y1, &y2], &mut s);
    assert_eq!(both, again, "co-realized reads changed on the second call");
    assert!(Tensor::to_list_many::<f32>(&[], &mut s).is_empty());
}
