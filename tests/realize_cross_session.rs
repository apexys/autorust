//! Regression: a tensor realized in one `Session` must be readable by a graph
//! realized in a different `Session`.
//!
//! The realized tensor's uop becomes a BUFFER leaf. A fresh session has no
//! alias for that uop id, so without the buffer stored on the node it used to
//! allocate a new, uninitialized base and silently read garbage.

use autorust::engine::session::Session;
use autorust::tensor::{Ctx, Tensor};

fn vals(n: usize, off: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 + off) * 0.25).collect()
}

#[test]
fn realized_tensor_is_readable_from_another_session() {
    let ctx = Ctx::new();
    let a = Tensor::from_slice(&ctx, &vals(24, 0.0), None, None).reshape([1, 2, 3, 4]);
    let b = Tensor::from_slice(&ctx, &vals(24, 3.0), None, None).reshape([1, 2, 3, 4]);
    let y = a.add(&b).mul(0.5);

    // Realize `y` in session 1.
    let mut s1 = Session::new();
    let y1 = y.to_list::<f32>(&mut s1);

    // Consume the (now realized) `y` from a graph read in session 2.
    let z = y.mul(2.0).add(&a);
    let mut s2 = Session::new();
    let z2 = z.to_list::<f32>(&mut s2);

    let expect: Vec<f32> = y1
        .iter()
        .zip(vals(24, 0.0).iter())
        .map(|(yy, aa)| yy * 2.0 + aa)
        .collect();
    let max = z2
        .iter()
        .zip(&expect)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(max < 1e-6, "cross-session read mismatch: max {max}");
}

/// Reading a parameter in a throwaway session and then reusing it in another
/// graph must keep the parameter's values (same root cause: the allocation
/// lives on the buffer node, not in the session that happened to allocate it).
#[test]
fn parameter_read_from_another_session() {
    let ctx = Ctx::new();
    let w = Tensor::from_slice(&ctx, &vals(12, 1.0), None, None).reshape([3, 4]);
    let x = Tensor::from_slice(&ctx, &vals(8, 0.0), None, None).reshape([2, 4]);
    let mut s1 = Session::new();
    let w_host = w.to_list::<f32>(&mut s1);
    // The same parameter in a fresh session, through a new graph.
    let y = x.dot(&w.transpose(0, 1));
    let mut s2 = Session::new();
    let got = y.to_list::<f32>(&mut s2);
    let xv = vals(8, 0.0);
    for r in 0..2 {
        for c in 0..3 {
            let mut expect = 0.0f32;
            for k in 0..4 {
                expect += xv[r * 4 + k] * w_host[c * 4 + k];
            }
            let d = (got[r * 3 + c] - expect).abs();
            assert!(d < 1e-5, "y[{r},{c}]={} expect {expect}", got[r * 3 + c]);
        }
    }
}

/// The same guarantee through the `*_fresh` path, which builds a throwaway
/// `Session` per read: a parameter realized elsewhere must still be aliased
/// (the temporary session allocates only what the new graph needs).
#[test]
fn parameter_read_through_fresh_session() {
    let ctx = Ctx::new();
    let w = Tensor::from_slice(&ctx, &vals(12, 1.0), None, None).reshape([3, 4]);
    let x = Tensor::from_slice(&ctx, &vals(8, 0.0), None, None).reshape([2, 4]);
    let mut s1 = Session::new();
    let w_host = w.to_list::<f32>(&mut s1);
    let y = x.dot(&w.transpose(0, 1)).relu();
    let got = y.to_list_fresh::<f32>();
    let xv = vals(8, 0.0);
    for r in 0..2 {
        for c in 0..3 {
            let mut expect = 0.0f32;
            for k in 0..4 {
                expect += xv[r * 4 + k] * w_host[c * 4 + k];
            }
            assert!(
                (got[r * 3 + c] - expect.max(0.0)).abs() < 1e-5,
                "y[{r},{c}]={} expect {expect}",
                got[r * 3 + c]
            );
        }
    }
}
