//! Arena lifetime: realizing a graph must leave no interned nodes behind once
//! the tensors are dropped.
//!
//! Two caches used to pin the arena: the process-wide compiled-program cache
//! stored the arena-local `PROGRAM` node (plus its rendered source, compiler
//! payload and the whole linearized kernel AST), and a `RANGE` cached its own
//! range list on the node (`Node.range_c -> Vec<UopId> -> node`, an `Rc` cycle).
//! A long-lived `Ctx` that compiled many kernels therefore grew without bound.

use autorust::engine::session::Session;
use autorust::tensor::{Ctx, Tensor};

fn realize_one(ctx: &Ctx, salt: f32) {
    let mut sess = Session::new();
    let x = Tensor::from_slice(ctx, &[1.0f32, 2.0, 3.0, 4.0], None, Some("INTERP"));
    let c = Tensor::from_slice(ctx, &[salt], None, Some("INTERP"));
    let y = x.mul(&c).add(&c).relu();
    let _ = y.to_list::<f32>(&mut sess);
}

/// Distinct kernels (different constants) must not accumulate live nodes in the
/// arena after the tensors are dropped, however many are compiled.
#[test]
fn compiled_programs_release_the_arena() {
    let ctx = Ctx::new();
    for i in 0..32 {
        realize_one(&ctx, i as f32 + 0.25);
    }
    assert_eq!(
        ctx.borrow().g.live_len(),
        0,
        "compiled programs or range caches pin arena nodes"
    );
}

/// The same graph scheduled repeatedly (cache hits) must also release.
#[test]
fn repeated_realize_releases_the_arena() {
    let ctx = Ctx::new();
    for _ in 0..8 {
        realize_one(&ctx, 0.25);
    }
    assert_eq!(
        ctx.borrow().g.live_len(),
        0,
        "arena nodes retained after repeats"
    );
}

/// A backward pass must not outlive the tensors. The VJP usually references the
/// op's output (`d(exp) = g * y`), which references the target, so a
/// node-owned `grad` closed an `Rc` cycle and kept the whole step alive until
/// `zero_grad`. The gradient now lives on the `Tensor` handle.
#[test]
fn gradients_release_the_arena() {
    let ctx = Ctx::new();
    {
        let x = Tensor::from_slice(&ctx, &[0.5f32, -0.5, 1.5, -1.5], None, Some("INTERP"))
            .to_param();
        let y = x.exp().mul(&x).sum(None, false, None);
        y.backward(std::slice::from_ref(&x), None);
        assert!(x.grad().is_some(), "backward must attach a gradient");
    }
    assert_eq!(
        ctx.borrow().g.live_len(),
        0,
        "dropping the tensors must release the gradient subgraph"
    );
}
