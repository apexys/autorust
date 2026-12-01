//! Range machinery for the scheduler (M4): `AxisType`, range construction,
//! and the `ranges` / `ended_ranges` / `get_idx` / `get_valid` properties
//! from uop/ops.py.

use super::UopId;
use super::arg::{Arg, EnumClass, EnumVal};
use super::ctx::UOpCtx;
use super::ops::Ops;
use super::sint::SVal;
use crate::dtype::ConstVal;
use crate::dtype::{self, BOOL};
use std::rc::Rc;

/// `AxisType` enum values, mirroring Python's `auto()` numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AxisType {
    /// Axis spanning the whole device (kernel launch dimension).
    Device = 1,
    /// Global axis of a single kernel.
    Global = 2,
    /// Warp-level axis.
    Warp = 3,
    /// Local (shared) memory axis.
    Local = 4,
    /// Weak symbolic axis, ordered like `Loop`.
    Weak = 5,
    /// Group-reduce axis.
    GroupReduce = 6,
    /// Reduce axis.
    Reduce = 7,
    /// Upcast (vectorization) axis.
    Upcast = 8,
    /// Unroll axis.
    Unroll = 9,
    /// Thread axis.
    Thread = 10,
    /// Placeholder axis, resolved later by the scheduler.
    Placeholder = 11,
    /// Loop axis.
    Loop = 12,
}

impl AxisType {
    /// Decode the `auto()` value of an `AxisType`, panicking on an unknown one.
    pub fn from_val(v: u16) -> AxisType {
        match v {
            1 => AxisType::Device,
            2 => AxisType::Global,
            3 => AxisType::Warp,
            4 => AxisType::Local,
            5 => AxisType::Weak,
            6 => AxisType::GroupReduce,
            7 => AxisType::Reduce,
            8 => AxisType::Upcast,
            9 => AxisType::Unroll,
            10 => AxisType::Thread,
            11 => AxisType::Placeholder,
            12 => AxisType::Loop,
            _ => panic!("TGERR: bad AxisType {v}"),
        }
    }

    /// The `AxisType` enum arg carrying this axis type.
    pub fn to_enum_val(self) -> EnumVal {
        EnumVal {
            class: EnumClass::AxisType,
            value: self as u16,
        }
    }

    /// Read an `AxisType` from an `Arg::Enum` member, panicking on mismatch.
    pub fn from_arg(a: &Arg) -> AxisType {
        match a {
            Arg::Enum(e) if e.class == EnumClass::AxisType => AxisType::from_val(e.value),
            other => panic!("TGERR: expected AxisType arg, got {other:?}"),
        }
    }

    /// RANGE arg axis type: the last tuple item (`arg[-1]` in python; a split
    /// range `pm_split_ranges` inserts an extra field before it).
    pub fn range_axis_type(ctx: &UOpCtx, r: UopId) -> AxisType {
        match ctx.arg_of(&r) {
            Arg::Seq { tuple: true, items } => {
                AxisType::from_arg(items.last().expect("TGERR: empty RANGE arg"))
            }
            other => panic!("TGERR: bad RANGE arg {other:?}"),
        }
    }

    /// RANGE arg axis id (position 0).
    pub fn range_axis_id(ctx: &UOpCtx, r: UopId) -> i64 {
        match ctx.arg_of(&r) {
            Arg::Seq { tuple: true, items } => match &items[0] {
                Arg::Int(i) => *i,
                other => panic!("TGERR: bad RANGE axis id {other:?}"),
            },
            other => panic!("TGERR: bad RANGE arg {other:?}"),
        }
    }
}

impl UOpCtx {
    /// `UOp.range(end, axis_id, axis_type)` (dtype=weakint, no extra srcs).
    pub fn range(&mut self, end: SVal, axis_id: i64, axis_type: AxisType) -> UopId {
        let end_u = self.sint_to_uop_dt(end, dtype::WEAKINT);
        let arg = Arg::Seq {
            tuple: true,
            items: vec![Arg::Int(axis_id), Arg::Enum(axis_type.to_enum_val())],
        };
        self.uop(Ops::Range, Some(dtype::WEAKINT), vec![end_u], arg)
    }

    /// `UOp.wmma(a, b, acc, dims, device, threads, tc_upcast_axes)` (ops.py:626).
    /// `arg=(dims, dtype_in, device, threads, tc_upcast_axes)`.
    #[allow(clippy::too_many_arguments)] // signature mirrors the tinygrad oracle
    pub fn wmma(
        &mut self,
        a: UopId,
        b: UopId,
        acc: UopId,
        dims: (i64, i64, i64),
        device: &str,
        threads: i64,
        tc_upcast_axes: Option<Vec<Vec<(i64, i64)>>>,
    ) -> UopId {
        let dtype_in = self.dt_of(&a);
        let dt = self.dt_of(&acc);
        let upcast = match tc_upcast_axes {
            Some(v) => Arg::Seq {
                tuple: true,
                items: v
                    .into_iter()
                    .map(|inner| Arg::Seq {
                        tuple: true,
                        items: inner
                            .into_iter()
                            .map(|(rn, sz)| Arg::Seq {
                                tuple: true,
                                items: vec![Arg::Int(rn), Arg::Int(sz)],
                            })
                            .collect(),
                    })
                    .collect(),
            },
            None => Arg::None,
        };
        let arg = Arg::Seq {
            tuple: true,
            items: vec![
                Arg::Seq {
                    tuple: true,
                    items: vec![Arg::Int(dims.0), Arg::Int(dims.1), Arg::Int(dims.2)],
                },
                Arg::Dtype(dtype_in),
                Arg::Str(device.to_string()),
                Arg::Int(threads),
                upcast,
            ],
        };
        self.uop(Ops::Wmma, Some(dt), vec![a, b, acc], arg)
    }

    /// `sint_to_uop(end, dtype)`.
    pub fn sint_to_uop_dt(&mut self, s: SVal, dt: crate::dtype::DTypeId) -> UopId {
        match s {
            SVal::U(u) => u,
            v => {
                let cv = match v {
                    SVal::I(i) => ConstVal::Int(i),
                    _ => panic!("TGERR: bad sint value"),
                };
                self.const_py(cv, Some(dt))
            }
        }
    }

    /// `u.end(*src)` — END with extra srcs, or self when none.
    pub fn end(&mut self, id: UopId, srcs: Vec<UopId>) -> UopId {
        if srcs.is_empty() {
            return id;
        }
        let mut all = vec![id];
        all.extend(srcs);
        self.uop(Ops::End, Some(crate::dtype::VOID), all, Arg::None)
    }

    /// `u.valid(cond)` — `cond.where(self, Invalid)` (no broadcast on scalars).
    pub fn valid(&mut self, id: UopId, cond: UopId) -> UopId {
        let inv = self.const_invalid();
        self.where_(cond, id, inv)
    }

    /// The `Invalid` const (bool dtype) used as an out-of-bounds marker.
    pub fn const_invalid(&mut self) -> UopId {
        self.uop(
            Ops::Const,
            Some(BOOL),
            vec![],
            Arg::Const(ConstVal::Invalid),
        )
    }

    /// `u.index(*srcs)` (ops.py:559): plain INDEX ctor, but fold
    /// `STACK.index(single_const)` to the indexed child (ops.py:561). tinygrad
    /// relies on this shortcut (e.g. `do_devectorize`'s `x.index(*idx_c)`);
    /// without it a `STACK` can leak into `LOAD`/`SHRINK`.
    pub fn index(&mut self, id: UopId, srcs: Vec<UopId>) -> UopId {
        // ops.py:561 — `len(srcs) == 1 and src[0].op is CONST and self.op is STACK`
        if srcs.len() == 1 && self.op_of(&srcs[0]) == Ops::Const && self.op_of(&id) == Ops::Stack {
            let i = match self.val(&srcs[0]) {
                ConstVal::Int(v) => v as usize,
                other => panic!("TGERR: non-int STACK index {other:?}"),
            };
            return self.srcs(&id)[i].clone();
        }
        let mut all = vec![id];
        all.extend(srcs);
        self.uop(Ops::Index, None, all, Arg::None)
    }

    /// `u.get_idx()` — the idx part of a WHERE-wrapped range.
    pub fn get_idx(&mut self, id: UopId) -> UopId {
        if self.op_of(&id) == Ops::Stack {
            let srcs = self.srcs(&id).to_vec();
            let idxs: Vec<UopId> = srcs.iter().map(|s| self.get_idx(s.clone())).collect();
            return crate::tensor::stack(self, idxs);
        }
        if self.op_of(&id) == Ops::Where {
            let srcs = self.srcs(&id);
            if srcs.len() >= 3 && self.is_invalid(&srcs[2]) {
                return srcs[1].clone();
            }
        }
        id
    }

    /// `u.get_valid()` — the valid part of a WHERE-wrapped range.
    pub fn get_valid(&mut self, id: UopId) -> UopId {
        if self.op_of(&id) == Ops::Stack {
            let srcs = self.srcs(&id).to_vec();
            let vs: Vec<UopId> = srcs.iter().map(|s| self.get_valid(s.clone())).collect();
            return crate::tensor::stack(self, vs);
        }
        if self.op_of(&id) == Ops::Where {
            let srcs = self.srcs(&id);
            if srcs.len() >= 3 && self.is_invalid(&srcs[2]) {
                return srcs[0].clone();
            }
        }
        self.const_bool(!self.is_invalid(&id))
    }

    /// `ended_ranges` property (ops.py:480).
    pub fn ended_ranges(&mut self, id: &UopId) -> Vec<UopId> {
        let (op, _dt, srcs, _arg, _tag) = self.snapshot(id);
        match op {
            Ops::End | Ops::Call | Ops::Function => {
                // python: self.src[range_start[op]:] — raw srcs, NOT recursive
                srcs[1..].to_vec()
            }
            Ops::Wmma => srcs[3..].to_vec(),
            Ops::Linear => srcs.to_vec(),
            Ops::Unshard => srcs[1..].to_vec(),
            Ops::After => {
                let mut ret = vec![];
                for s in &srcs[1..] {
                    ret.extend(self.ended_ranges(s));
                }
                ret
            }
            Ops::Reduce => srcs[1..].to_vec(),
            Ops::Stage => srcs[1..].to_vec(),
            _ => vec![],
        }
    }

    /// `_ranges`+`ranges` recursive property (ops.py:489/504), memoized on the
    /// node (`Node.range_c`). Insertion-ordered like the Python dict.
    ///
    /// tinygrad computes this as a `@recursive_property`: a node's ranges are
    /// the union of its children's (already cached) ranges, so it is O(1)
    /// amortized per node. The port used to `toposort` the *whole* subtree on
    /// every cache miss, which made `split_store` quadratic in the number of
    /// kernels: 275 calls × ~3200-node subtrees = 880k node visits, 632 ms of
    /// a 659 ms `split_kernels`. Walk post-order but **stop at cached nodes**.
    pub fn ranges(&mut self, id: &UopId) -> Rc<Vec<UopId>> {
        // A RANGE is its own range, and its cached list would contain a strong
        // clone of itself (`Node.range_c -> Vec<UopId> -> node`), an `Rc` cycle
        // that leaked every range ever inspected once the graph was dropped.
        // Compute it on demand instead — `{self} | self._ranges`, exactly like
        // upstream's `ranges` property (whose `functools.cache` the Python GC
        // cleans up). RANGE nodes are small, so the miss cost is negligible.
        if id.op == Ops::Range {
            return Rc::new(self.ranges_uncached(id));
        }
        if let Some(Some(cached)) = id.range_c.borrow().clone() {
            return cached;
        }
        thread_local! {
            static IN_PROGRESS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        // Iterative post-order so deep index chains can't blow the stack.
        let mut stack: Vec<(UopId, bool)> = vec![(id.clone(), false)];
        while let Some((n, expanded)) = stack.pop() {
            if n.range_c.borrow().is_some() {
                continue;
            }
            if expanded {
                // RANGE roots return above; an interior RANGE must not cache a
                // list that contains itself (see `ranges`).
                if n.op != Ops::Range {
                    let r = Rc::new(self.ranges_uncached(&n));
                    *n.range_c.borrow_mut() = Some(Some(r));
                }
                IN_PROGRESS.with(|ip| {
                    let mut ip = ip.borrow_mut();
                    ip.retain(|&x| x != n.id());
                });
                continue;
            }
            IN_PROGRESS.with(|ip| {
                let mut ip = ip.borrow_mut();
                if ip.contains(&n.id()) {
                    panic!(
                        "TGERR: range cycle detected: node {} (op {:?})",
                        n.id(),
                        n.op
                    );
                }
                ip.push(n.id());
            });
            stack.push((n.clone(), true));
            for s in n.srcs.iter().rev() {
                if s.range_c.borrow().is_none() {
                    stack.push((s.clone(), false));
                }
            }
        }
        match id.range_c.borrow().clone() {
            Some(Some(r)) => r,
            _ => unreachable!("TGERR: ranges({}) did not complete", id.id()),
        }
    }

    fn ranges_uncached(&mut self, id: &UopId) -> Vec<UopId> {
        let mut ret: Vec<UopId> = vec![];
        let srcs = id.srcs.clone();
        for s in &srcs {
            for u in self.ranges(s).iter() {
                if !ret.contains(u) {
                    ret.push(u.clone());
                }
            }
        }
        for er in self.ended_ranges(id) {
            if er.op == Ops::Range {
                ret.retain(|u| u != &er);
            } else {
                let er_ranges = self.ranges(&er);
                ret.retain(|u| !er_ranges.contains(u));
            }
        }
        if id.op == Ops::Range && !ret.contains(id) {
            ret.insert(0, id.clone());
        }
        ret
    }

    /// `u.bufferize(*rngs, arg=opts)` — STAGE node.
    pub fn stage(&mut self, id: UopId, rngs: Vec<UopId>, arg: Arg) -> UopId {
        let dt = self.dt_of(&id);
        let mut srcs = vec![id];
        srcs.extend(rngs);
        self.uop(Ops::Stage, Some(dt), srcs, arg)
    }
}

/// `new_range(s, axistype)` from IndexingContext: 1-sized ranges become CONST 0
/// (python `resolve(s != 1)` — raises on symbolic ambiguity).
pub fn new_range(ctx: &mut UOpCtx, s: SVal, axistype: AxisType) -> UopId {
    if let SVal::U(ref u) = s
        && ctx.op_of(u) == Ops::Range
    {
        return u.clone();
    }
    // lenient like resolve_ord's other callers: ambiguous symbolic sizes make a
    // range (the CONST-0 path only matters for concrete 1-sized axes)
    if ctx.resolve_ord(s.clone(), super::ctx::CmpOrd::Ne, SVal::I(1), true) {
        ctx.range(s, ctx.range_idx, axistype)
    } else {
        ctx.const_py(ConstVal::Int(0), Some(dtype::WEAKINT))
    }
}
