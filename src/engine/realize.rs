//! `engine/realize.py` + `codegen/__init__.py` to_program (M6).
//!
//! `to_program` lowers a kernel AST (SINK with KernelInfo) into a PROGRAM uop:
//! full_rewrite_to_sink → ProgramInfo::from_sink → linearize → SOURCE →
//! BINARY, cached per AST (python's to_program_cache). `compile_linear`
//! swaps PROGRAMs into the LINEAR's CALLs; `run_linear` executes every CALL
//! through the device (exec_copy / exec_kernel).

use std::collections::HashMap;
use std::rc::Rc;

use crate::codegen::linearize::{linearize, pm_linearize_cleanups};
use crate::codegen::pipeline::full_rewrite_to_sink_with;
use crate::renderer::cstyle::to_function_name_pub;
use crate::runtime::buffer::{BufTable, OpaqueView, buffer_of};
use crate::runtime::device::{TinyElf, device};
use crate::uop::arg::{Arg, DataArg};
use crate::uop::ctx::UOpCtx;
use crate::uop::graph::UopId;
use crate::uop::ops::Ops;
use crate::uop::sint::SVal;

// ---------------- ProgramInfo ----------------

/// `ProgramInfo` (ops.py:1215) — the PROGRAM arg dataclass.
#[derive(Clone, Debug, Default)]
pub struct ProgramInfo {
    /// Rendered kernel function name.
    pub name: String,
    /// Global launch dimensions.
    pub global_size: Vec<i64>,
    /// Local (workgroup) dimensions, `None` for the backend default.
    pub local_size: Option<Vec<i64>>,
    /// Variable ids whose values the kernel receives at launch.
    pub vars: Vec<i64>,
    /// Buffer slots passed as kernel arguments.
    pub globals: Vec<i64>,
    /// Buffer slots that are kernel outputs.
    pub outs: Vec<i64>,
    /// Buffer slots that are kernel inputs.
    pub ins: Vec<i64>,
}

fn seq(items: Vec<i64>) -> Arg {
    Arg::Seq {
        tuple: true,
        items: items.into_iter().map(Arg::Int).collect(),
    }
}

fn seq_of(arg: &Arg) -> Vec<i64> {
    match arg {
        Arg::Seq { items, .. } => items.iter().filter_map(|a| a.as_int()).collect(),
        other => panic!("TGERR: ProgramInfo seq field {other:?}"),
    }
}

impl ProgramInfo {
    /// Encode as a `DataArg` (the PROGRAM uop arg).
    pub fn to_arg(&self) -> Arg {
        Arg::Data(DataArg {
            tag: "ProgramInfo".into(),
            fields: vec![
                ("name".into(), Arg::Str(self.name.clone())),
                ("global_size".into(), seq(self.global_size.clone())),
                (
                    "local_size".into(),
                    match &self.local_size {
                        Some(l) => seq(l.clone()),
                        None => Arg::None,
                    },
                ),
                ("vars".into(), seq(self.vars.clone())),
                ("globals".into(), seq(self.globals.clone())),
                ("outs".into(), seq(self.outs.clone())),
                ("ins".into(), seq(self.ins.clone())),
            ],
        })
    }

    /// Decode a [`ProgramInfo`] from its `DataArg` encoding.
    pub fn from_arg(arg: &Arg) -> ProgramInfo {
        let Arg::Data(d) = arg else {
            panic!("TGERR: PROGRAM arg {arg:?}")
        };
        assert!(d.tag == "ProgramInfo", "TGERR: PROGRAM arg tag {}", d.tag);
        ProgramInfo {
            name: d.get("name").as_str().unwrap_or("test").to_string(),
            global_size: seq_of(d.get("global_size")),
            local_size: match d.get("local_size") {
                Arg::None => None,
                a => Some(seq_of(a)),
            },
            vars: seq_of(d.get("vars")),
            globals: seq_of(d.get("globals")),
            outs: seq_of(d.get("outs")),
            ins: seq_of(d.get("ins")),
        }
    }

    /// `ProgramInfo.launch_dims` (ops.py:1231) — corpus dims are concrete.
    pub fn launch_dims(
        &self,
        _var_vals: &HashMap<String, i64>,
    ) -> ([usize; 3], Option<[usize; 3]>) {
        let mut gs = [1usize; 3];
        for (i, v) in self.global_size.iter().enumerate().take(3) {
            gs[i] = *v as usize;
        }
        let ls = self.local_size.as_ref().map(|l| {
            let mut out = [1usize; 3];
            for (i, v) in l.iter().enumerate().take(3) {
                out[i] = *v as usize;
            }
            out
        });
        (gs, ls)
    }

    /// `ProgramInfo.vals` (ops.py:1236) — ALU param bindings; corpus has no
    /// Variables, so this is empty.
    pub fn vals(&self, _var_vals: &HashMap<String, i64>) -> Vec<i64> {
        Vec::new()
    }
}

/// Walk a LOAD/STORE src[0] chain (INDEX/SHRINK/CAST/BITCAST) down to the
/// buffer PARAM uop (python `idx.src[0].buf_uop`).
fn buf_param_of(ctx: &mut UOpCtx, mut idx: UopId) -> Option<UopId> {
    while matches!(
        ctx.op_of(&idx),
        Ops::Index | Ops::Shrink | Ops::Cast | Ops::Bitcast
    ) {
        idx = ctx.srcs(&idx)[0].clone();
    }
    if matches!(ctx.op_of(&idx), Ops::Param | Ops::Buffer) {
        Some(idx)
    } else {
        None
    }
}

/// `ProgramInfo.from_sink` (ops.py:1239).
pub fn program_info_from_sink(ctx: &mut UOpCtx, sink: UopId) -> ProgramInfo {
    let mut vars: Vec<i64> = Vec::new();
    let mut globals: Vec<i64> = Vec::new();
    let mut outs: Vec<i64> = Vec::new();
    let mut ins: Vec<i64> = Vec::new();
    let mut global_size: Vec<i64> = vec![1, 1, 1];
    let mut local_size: Option<Vec<i64>> = Some(vec![1, 1, 1]);
    let name = match ctx.arg_of(&sink) {
        Arg::Data(d) if d.tag == "KernelInfo" => {
            d.get("name").as_str().unwrap_or("test").to_string()
        }
        _ => "test".to_string(),
    };
    for u in ctx.toposort(&sink).iter() {
        match ctx.op_of(u) {
            Ops::Param => {
                let Arg::Param(p) = ctx.arg_of(u) else {
                    continue;
                };
                // Slot `-1` is a named symbolic variable (`UOpCtx::variable`)
                // that never got a kernel slot. tinygrad numbers these in
                // `pm_number_params` and binds them through `var_vals`; the port
                // has neither, so letting one through used to emit an invalid
                // argument (`data-1_`) and, worse, made the INTERP reference
                // backend read 0. Fail loudly instead of silently computing the
                // wrong tensor.
                assert!(
                    p.slot >= 0,
                    "TGERR: unbound symbolic variable {:?} reached codegen (slot -1); \
                     this build has no variable binding, substitute a constant first",
                    p.name
                );
                if p.addrspace == Some(crate::dtype::AddrSpace::Alu) {
                    if !vars.contains(&p.slot) {
                        vars.push(p.slot);
                    }
                } else if !globals.contains(&p.slot) {
                    globals.push(p.slot);
                }
            }
            Ops::Store | Ops::Load => {
                let s0 = ctx.srcs(u)[0].clone();
                if let Some(buf) = buf_param_of(ctx, s0)
                    && let Arg::Param(p) = ctx.arg_of(&buf)
                    && p.addrspace != Some(crate::dtype::AddrSpace::Alu)
                {
                    let list = if ctx.op_of(u) == Ops::Store {
                        &mut outs
                    } else {
                        &mut ins
                    };
                    if !list.contains(&p.slot) {
                        list.push(p.slot);
                    }
                }
            }
            Ops::Special => {
                let Arg::Str(s) = ctx.arg_of(u) else { continue };
                let which = s.as_bytes()[0];
                if which == b'i' {
                    local_size = None;
                }
                let dim: usize = s[s.len() - 1..].parse().unwrap_or(0);
                let ext = match ctx.ssimplify(ctx.srcs(u)[0].clone()) {
                    Ok(SVal::I(v)) => v as i64,
                    other => panic!("TGERR: from_sink SPECIAL {other:?}"),
                };
                if which == b'l' {
                    if let Some(l) = &mut local_size {
                        l[dim] = ext;
                    }
                } else if which == b'g' {
                    global_size[dim] = ext;
                }
            }
            _ => {}
        }
    }
    vars.sort_unstable();
    globals.sort_unstable();
    globals.dedup();
    outs.sort_unstable();
    outs.dedup();
    ins.sort_unstable();
    ins.dedup();
    ProgramInfo {
        name,
        global_size,
        local_size,
        vars,
        globals,
        outs,
        ins,
    }
}

// ---------------- to_program ----------------

/// Arena-independent artifacts of one compiled kernel.
///
/// This is what the session/process/disk caches store. It deliberately holds no
/// [`UopId`]: a cached program that pointed into the arena that compiled it kept
/// that arena's PROGRAM node, rendered source, compiler payload and the whole
/// linearized kernel AST alive for the life of the cache (the global cache is
/// process-wide and capped at 1024 entries), even after the arena was dropped.
pub struct ProgramArtifacts {
    /// Its decoded [`ProgramInfo`].
    pub pi: ProgramInfo,
    /// The compiled artifact.
    pub elf: Rc<TinyElf>,
    /// The rendered kernel source (the compiler input).
    pub source: String,
    /// Content hash of [`ProgramArtifacts::elf`]'s `lib`, computed once at
    /// compile time. `Device::runtime` keys its program cache on this;
    /// recomputing it per launch cost 0.22 ms (97% of a kernel launch) on the
    /// DA3 replay path.
    pub elf_key: u64,
    /// Optional host-side operation (cuBLAS GEMM). When present the backend's
    /// `host_exec` dispatcher runs it instead of `elf`.
    pub host: Option<DataArg>,
}

/// A compiled kernel bound to the arena that consumes it: the CALLable PROGRAM
/// node plus the shared, arena-independent artifacts.
pub struct CompiledProg {
    /// The PROGRAM uop that was lowered and compiled (arena-local).
    pub uop: UopId,
    /// The cached artifacts (shared with other arenas).
    pub artifacts: Rc<ProgramArtifacts>,
}

impl std::ops::Deref for CompiledProg {
    type Target = ProgramArtifacts;
    fn deref(&self) -> &ProgramArtifacts {
        &self.artifacts
    }
}

/// `to_program_cache` — the JIT cache. Keyed by a **content hash of the AST
/// DAG** (`Graph::content_key`, mirroring tinygrad `ast.key`), so compiled
/// programs are reused across arena resets / graph rebuilds (we rebuild the
/// front-end graph every realize but skip re-lowering/re-rendering/re-compiling
/// on a hit). Stores **arena-independent artifacts only** (`Rc<ProgramArtifacts>`:
/// source text, `Rc<TinyElf>`, `ProgramInfo`), never device buffers and never
/// `UopId`s, so it can't hold VRAM or pin a dead arena. Optionally LRU-capped so
/// it can't grow unbounded on dynamic-shape workloads.
pub struct ProgCache {
    map: HashMap<u64, Rc<ProgramArtifacts>>,
    /// Last-use tick per resident key (LRU order). Empty while uncapped.
    recency: HashMap<u64, u64>,
    clock: u64,
    cap: usize,
    /// Observability: number of `to_program` lookups that found a cached program.
    pub hits: u64,
    /// Observability: number of `to_program` lookups that had to lower+compile.
    pub misses: u64,
}

impl Default for ProgCache {
    fn default() -> Self {
        ProgCache::new()
    }
}

impl ProgCache {
    /// Unbounded cache (no eviction).
    pub fn new() -> Self {
        ProgCache {
            map: HashMap::new(),
            recency: HashMap::new(),
            clock: 0,
            cap: usize::MAX,
            hits: 0,
            misses: 0,
        }
    }
    /// LRU-capped cache: once more than `cap` entries are live, the least-recently
    /// used is dropped.
    pub fn capped(cap: usize) -> Self {
        ProgCache {
            map: HashMap::new(),
            recency: HashMap::new(),
            clock: 0,
            cap,
            hits: 0,
            misses: 0,
        }
    }
    fn touch(&mut self, key: u64) {
        // An uncapped cache never evicts, so it must not keep LRU bookkeeping.
        if self.cap == usize::MAX {
            return;
        }
        self.clock += 1;
        self.recency.insert(key, self.clock);
    }
    /// Look up a compiled program, recording the hit/miss and refreshing its LRU position.
    pub fn get(&mut self, key: u64) -> Option<Rc<ProgramArtifacts>> {
        let p = self.map.get(&key).cloned();
        if p.is_some() {
            self.hits += 1;
            self.touch(key);
        } else {
            self.misses += 1;
        }
        p
    }
    /// Number of cached programs currently resident.
    pub fn len(&self) -> usize {
        self.map.len()
    }
    /// Whether the cache holds no programs.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    /// Insert or replace a compiled program, evicting LRU entries past the cap.
    pub fn insert(&mut self, key: u64, cp: Rc<ProgramArtifacts>) {
        self.map.insert(key, cp);
        // Uncapped: no LRU bookkeeping at all (see `touch`).
        if self.cap == usize::MAX {
            return;
        }
        self.touch(key);
        while self.map.len() > self.cap {
            // Eviction is the only O(n) operation, and it runs once per miss that
            // overflows the cap (not once per hit). Keys are unique ticks, so the
            // minimum is the least-recently used entry.
            let Some(victim) = self
                .recency
                .iter()
                .min_by_key(|(_, t)| **t)
                .map(|(k, _)| *k)
            else {
                break;
            };
            self.recency.remove(&victim);
            self.map.remove(&victim);
        }
    }
}

thread_local! {
    /// Process-wide lowered-program cache, keyed by `(device, AST content)`.
    ///
    /// The session cache avoids re-lowering within one persistent session; this
    /// one also covers new/fresh sessions (`*_fresh`, eager loops that create a
    /// session per call). The artifacts are arena-independent (the reuse path
    /// re-interns a fresh PROGRAM node), so a content hit is safe. Capped so a
    /// long-lived process cannot grow without bound.
    static GLOBAL_PROGS: std::cell::RefCell<ProgCache> =
        std::cell::RefCell::new(ProgCache::capped(1024));
}

fn global_program_key(dev: &crate::runtime::device::Compiled, content_key: u64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    dev.device.hash(&mut h);
    // The JSON content key was already computed by the caller (the AST hash is a
    // full toposort); hash the value again rather than re-deriving the graph.
    content_key.hash(&mut h);
    h.finish()
}

/// FNV-1a over the rendered source: the PROGRAM node's identity tag.
///
/// A [`ProgramInfo`] does not identify the rendered source (the name only
/// encodes the loop structure, and the grid is the same), so two kernels with
/// different code must not intern to the same PROGRAM uop — `CALL(program,
/// args)` would then collide and the second kernel would silently run the
/// first one's code. The source hash is the one field that distinguishes them
/// without storing the source, the binary or the kernel AST in the graph.
fn source_id(source: &str) -> u64 {
    source.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Bind cached artifacts to an arena: intern the CALLable PROGRAM node.
///
/// The node has no `srcs`; its identity is `(ProgramInfo, source hash)`, so a
/// cache hit and a fresh compile of the same kernel intern to the same node,
/// while distinct kernels stay distinct.
fn bind_program(ctx: &mut UOpCtx, art: Rc<ProgramArtifacts>) -> Rc<CompiledProg> {
    let uop = ctx.uop_tag(
        Ops::Program,
        Some(crate::dtype::VOID),
        vec![],
        art.pi.to_arg(),
        Arg::UInt(source_id(&art.source)),
    );
    Rc::new(CompiledProg {
        uop,
        artifacts: art,
    })
}

/// A rendered kernel waiting for its compile step (parallel-compile batch).
struct PreparedProgram {
    key: u64,
    gkey: u64,
    lst: Vec<UopId>,
    pi: ProgramInfo,
    src_text: String,
    dev: Rc<crate::runtime::device::Compiled>,
}

enum Prepared {
    /// Cache/global hit or a host-dispatch kernel: no compilation needed.
    Ready(Rc<ProgramArtifacts>),
    Compile(Box<PreparedProgram>),
}

/// Everything a warm process needs to rebuild a compiled kernel without running
/// the codegen pipeline (see `program_from_rendered`).
#[derive(nanoserde::SerJson, nanoserde::DeJson)]
struct RenderedEntry {
    name: String,
    global_size: Vec<i64>,
    local_size: Option<Vec<i64>>,
    vars: Vec<i64>,
    globals: Vec<i64>,
    outs: Vec<i64>,
    ins: Vec<i64>,
    sig_slots: Vec<i64>,
    sig_dtypes: Vec<i64>,
    source: String,
}

impl RenderedEntry {
    fn new(
        pi: &ProgramInfo,
        source: &str,
        signature: &[(i64, crate::dtype::DTypeId)],
    ) -> RenderedEntry {
        RenderedEntry {
            name: pi.name.clone(),
            global_size: pi.global_size.clone(),
            local_size: pi.local_size.clone(),
            vars: pi.vars.clone(),
            globals: pi.globals.clone(),
            outs: pi.outs.clone(),
            ins: pi.ins.clone(),
            sig_slots: signature.iter().map(|(s, _)| *s).collect(),
            sig_dtypes: signature.iter().map(|(_, d)| d.0 as i64).collect(),
            source: source.to_string(),
        }
    }
    fn pi(&self) -> ProgramInfo {
        ProgramInfo {
            name: self.name.clone(),
            global_size: self.global_size.clone(),
            local_size: self.local_size.clone(),
            vars: self.vars.clone(),
            globals: self.globals.clone(),
            outs: self.outs.clone(),
            ins: self.ins.clone(),
        }
    }
    fn signature(&self) -> Vec<(i64, crate::dtype::DTypeId)> {
        self.sig_slots
            .iter()
            .zip(&self.sig_dtypes)
            .map(|(s, d)| (*s, crate::dtype::DTypeId(*d as u16)))
            .collect()
    }
    fn from_json(text: &str) -> Option<RenderedEntry> {
        nanoserde::DeJson::deserialize_json(text).ok()
    }
    fn to_json(&self) -> String {
        nanoserde::SerJson::serialize_json(self)
    }
}

/// `to_elf` signature: non-ALU PARAMs, in linear order.
fn signature_from_linear(
    ctx: &UOpCtx,
    lst: &[UopId],
) -> Vec<(i64, crate::dtype::DTypeId)> {
    let mut signature: Vec<(i64, crate::dtype::DTypeId)> = Vec::new();
    for u in lst {
        if ctx.op_of(u) == Ops::Param
            && let Arg::Param(p) = ctx.arg_of(u)
            && p.addrspace != Some(crate::dtype::AddrSpace::Alu)
        {
            signature.push((p.slot, ctx.dt_of(u)));
        }
    }
    signature
}

/// Fingerprint of the running binary (crate version + executable mtime/size).
/// Any rebuild changes it, so a rendered cache entry cannot outlive the codegen
/// that produced it.
fn build_fingerprint() -> u64 {
    use std::hash::{Hash, Hasher};
    static FP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FP.get_or_init(|| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        env!("CARGO_PKG_VERSION").hash(&mut h);
        if let Ok(exe) = std::env::current_exe()
            && let Ok(md) = std::fs::metadata(&exe)
        {
            md.len().hash(&mut h);
            if let Ok(t) = md.modified() {
                t.hash(&mut h);
            }
        }
        h.finish()
    })
}

/// Key for the rendered-source disk cache: AST content + device + all settings
/// that influence codegen + the running build.
fn render_cache_key(ctx: &UOpCtx, gkey: u64) -> Option<String> {
    if !crate::engine::disk_cache::cache_enabled() {
        return None;
    }
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!("{:?}", ctx.settings).hash(&mut h);
    // Renderer knobs that change the emitted module but are not `Settings`.
    for k in ["USE_TC", "TC_OPT", "TC_SELECT", "VK_NO_FMA", "VK_NO_UNROLL"] {
        crate::helpers::env::get(k).hash(&mut h);
    }
    build_fingerprint().hash(&mut h);
    Some(format!("{gkey:016x}:{:016x}", h.finish()))
}

/// Rebuild a `CompiledProg` from a rendered-cache entry. The PTX itself comes
/// from the compiler's source-keyed disk cache.
fn program_from_rendered(
    entry: RenderedEntry,
    dev: &Rc<crate::runtime::device::Compiled>,
    cache: &mut ProgCache,
    key: u64,
    gkey: u64,
) -> Rc<ProgramArtifacts> {
    let pi = entry.pi();
    let signature = entry.signature();
    let lib = dev.compiler.compile_cached(&entry.source);
    let elf = Rc::new(TinyElf {
        lib,
        name: to_function_name_pub(&pi.name),
        signature,
    });
    let elf_key = crate::runtime::device::elf_key(&elf);
    let art = Rc::new(ProgramArtifacts {
        pi,
        elf,
        source: entry.source,
        elf_key,
        host: None,
    });
    cache.insert(key, art.clone());
    GLOBAL_PROGS.with(|g| g.borrow_mut().insert(gkey, art.clone()));
    art
}

/// Render one kernel and return either a ready program or the source to compile.
fn prepare_program(
    ctx: &mut UOpCtx,
    ast: UopId,
    dev: &Rc<crate::runtime::device::Compiled>,
    cache: &mut ProgCache,
) -> Prepared {
    let key = ctx.g.content_key(&ast);
    let gkey = global_program_key(dev, key);
    if crate::engine::prof::enabled() {
        // Kernel AST size, for comparing against tinygrad (see CURRENT_STATE 8.34).
        crate::engine::prof::acc("codegen.ast_nodes", ctx.toposort(&ast).len() as f64);
    }
    if let Some(p) = cache.get(key) {
        // The artifacts are arena-independent (the key is content-based by
        // design); the caller binds them to this ctx with a fresh PROGRAM node.
        return Prepared::Ready(p);
    }
    if let Some(p) = GLOBAL_PROGS.with(|g| g.borrow_mut().get(gkey)) {
        crate::engine::prof::count("codegen.global_prog_hit");
        cache.insert(key, p.clone());
        return Prepared::Ready(p);
    }
    // Host-dispatch kernel (library GEMM): no rendering/compilation. The AST is
    // still walked for its buffer slots so the executor can resolve `bufs`.
    if let Some(gemm) = crate::schedule::host_gemm::host_gemm_of(ctx, &ast) {
        let pi = program_info_from_sink(ctx, ast.clone());
        let host = gemm.to_data();
        // Two host GEMMs can share a name/grid while differing in the
        // contraction, and the host op is not part of `ProgramInfo`. The
        // dispatch string is the artifact's source, so the source hash keeps
        // their PROGRAM nodes (and CALLs) distinct.
        let source = format!("host_gemm:{host:?}");
        let art = Rc::new(ProgramArtifacts {
            pi,
            elf: Rc::new(TinyElf {
                lib: Vec::new(),
                name: "host_gemm".into(),
                signature: Vec::new(),
            }),
            source,
            elf_key: 0,
            host: Some(host),
        });
        cache.insert(key, art.clone());
        GLOBAL_PROGS.with(|g| g.borrow_mut().insert(gkey, art.clone()));
        return Prepared::Ready(art);
    }
    // Rendered-source cache: rendering a kernel is ~30 individual graph
    // rewrites (~4 s over a ViT train step), while the compiled PTX is already
    // cached by source text. Store the render result under the AST content key
    // so a second process can skip straight to compilation. The key includes
    // the running binary's fingerprint (mtime + size), so a codegen change
    // invalidates it.
    let render_key = render_cache_key(ctx, gkey).unwrap_or_default();
    if !render_key.is_empty()
        && let Some(entry) = crate::engine::disk_cache::get("render", &render_key)
            .and_then(|t| RenderedEntry::from_json(&t))
    {
        crate::engine::prof::count("codegen.render_cache_hit");
        return Prepared::Ready(program_from_rendered(entry, dev, cache, key, gkey));
    }
    crate::engine::prof::count("codegen.misses");
    let render_t = crate::engine::prof::enabled().then(std::time::Instant::now);
    // 1. full_rewrite_to_sink
    let optimize = matches!(ctx.tag_of(&ast), Arg::None);
    let t_sink = crate::engine::prof::enabled().then(std::time::Instant::now);
    let sunk = full_rewrite_to_sink_with(ctx, ast, dev.renderer.facts(), optimize);
    if let Some(t) = t_sink {
        crate::engine::prof::add("codegen.sink", t.elapsed().as_secs_f64());
    }
    #[cfg(feature = "dump")]
    if crate::helpers::env::get("TG_DUMP_IDX").is_some() {
        crate::codegen::postrange::dump_index_exprs(ctx, sunk.clone(), "SUNK");
    }
    // 2. do_linearize: linearize + pm_linearize_cleanups
    let t_lin = crate::engine::prof::enabled().then(std::time::Instant::now);
    let lst = linearize(ctx, sunk.clone());
    #[cfg(feature = "dump")]
    if crate::helpers::env::get("TG_DUMP_IDX").is_some() {
        crate::codegen::postrange::dump_lst_index_offsets(ctx, &lst, "LINEAR");
    }
    let lst = pm_linearize_cleanups(ctx, lst);
    // 3. ProgramInfo.from_sink, over the *linear* body: `pm_linearize_cleanups`
    // can rewrite nodes (a kernel built after the split walk in particular), and
    // `globals` must agree with the ELF signature, which is built from `lst`.
    let t_pi = crate::engine::prof::enabled().then(std::time::Instant::now);
    let pi = program_info_from_list(ctx, sunk.clone(), &lst);
    if let Some(t) = t_pi {
        crate::engine::prof::add("codegen.pi", t.elapsed().as_secs_f64());
    }
    if let Some(t) = t_lin {
        crate::engine::prof::add("codegen.linearize", t.elapsed().as_secs_f64());
    }
    #[cfg(feature = "dump")]
    if crate::helpers::env::get("TG_DUMP_IDX").is_some() {
        crate::codegen::postrange::dump_lst_index_offsets(ctx, &lst, "CLEAN");
    }
    // 4. do_render: SOURCE through the device's renderer seam
    let t_src = crate::engine::prof::enabled().then(std::time::Instant::now);
    let src_text = dev.renderer.render(ctx, &lst);
    if let Some(t) = t_src {
        crate::engine::prof::add("codegen.source", t.elapsed().as_secs_f64());
    }
    #[cfg(feature = "dump")]
    if crate::helpers::env::get("TG_DUMP_SRC").is_some() {
        let pname = crate::codegen::postrange::kernel_name(ctx, &lst);
        eprintln!(
            "SRC### BEGIN name={} dev={}",
            pname,
            dev.renderer.facts().device
        );
        eprintln!("{src_text}");
        eprintln!("SRC### END name={}", pname);
    }
    #[cfg(feature = "dump")]
    if crate::helpers::env::get("TG_DUMP_LST").is_some() {
        let pname = crate::codegen::postrange::kernel_name(ctx, &lst);
        eprintln!("LST### BEGIN name={}", pname);
        for o in &lst {
            let (op, _dt, so, arg, tag) = ctx.snapshot(o);
            let tag_s = match &tag {
                crate::uop::arg::Arg::Int(i) => format!(" tag={}", i),
                _ => String::new(),
            };
            let srcs: Vec<String> = so.iter().map(|s| s.id().to_string()).collect();
            eprintln!(
                "LST {} {:?}({}){} arg={:?}",
                o.id(),
                op,
                srcs.join(","),
                tag_s,
                arg
            );
        }
        eprintln!("LST### END name={}", pname);
    }
    if let Some(t) = render_t {
        crate::engine::prof::add("codegen.render", t.elapsed().as_secs_f64());
    }
    if !render_key.is_empty() {
        let entry = RenderedEntry::new(&pi, &src_text, &signature_from_linear(ctx, &lst));
        crate::engine::disk_cache::put("render", &render_key, &entry.to_json());
    }
    Prepared::Compile(Box::new(PreparedProgram {
        key,
        gkey,
        lst,
        pi,
        src_text,
        dev: dev.clone(),
    }))
}

/// Build the PROGRAM/ELF from a rendered kernel and its compiled bytes.
fn finish_program(
    ctx: &mut UOpCtx,
    p: PreparedProgram,
    lib: Vec<u8>,
    cache: &mut ProgCache,
) -> Rc<ProgramArtifacts> {
    let PreparedProgram {
        key,
        gkey,
        lst,
        pi,
        src_text,
        dev: _,
    } = p;
    let signature = signature_from_linear(ctx, &lst);
    let elf = Rc::new(TinyElf {
        lib,
        name: to_function_name_pub(&pi.name),
        signature,
    });
    let elf_key = crate::runtime::device::elf_key(&elf);
    let art = Rc::new(ProgramArtifacts {
        pi,
        elf,
        source: src_text,
        elf_key,
        host: None,
    });
    cache.insert(key, art.clone());
    GLOBAL_PROGS.with(|g| g.borrow_mut().insert(gkey, art.clone()));
    art
}

/// `to_program` (codegen/__init__.py:500) — cached do_to_program. The device
/// supplies its renderer (facts + render) and compiler through the public
/// backend seams.
pub fn to_program(
    ctx: &mut UOpCtx,
    ast: UopId,
    dev: &Rc<crate::runtime::device::Compiled>,
    cache: &mut ProgCache,
) -> Rc<CompiledProg> {
    match prepare_program(ctx, ast, dev, cache) {
        Prepared::Ready(art) => bind_program(ctx, art),
        Prepared::Compile(p) => {
            let lib = dev.compiler.compile_cached(&p.src_text);
            let art = finish_program(ctx, *p, lib, cache);
            bind_program(ctx, art)
        }
    }
}

// ---------------- compile_linear + run_linear ----------------

/// `lower_and_compile` (realize.py:263) — swap compiled PROGRAMs into every
/// SINK-ast CALL of the linear. Returns the new linear plus per-call
/// CompiledProgs (keyed by the new CALL uop).
pub fn compile_linear(
    ctx: &mut UOpCtx,
    linear: UopId,
    cache: &mut ProgCache,
) -> (UopId, HashMap<u32, Rc<CompiledProg>>) {
    let calls = ctx.srcs(&linear).to_vec();
    // Phase 1: render serially (needs the arena), collecting the sources that
    // still need compiling. Cache hits and host kernels are ready immediately.
    let mut ready: HashMap<u32, Rc<CompiledProg>> = HashMap::new();
    let mut pending: Vec<(u32, PreparedProgram)> = Vec::new();
    for c in &calls {
        let ast = ctx.srcs(c)[0].clone();
        if ctx.op_of(&ast) != Ops::Sink {
            continue;
        }
        // device from the first global arg's buffer
        let first_arg = ctx.srcs(c)[1].clone();
        let dev_name = buffer_of(ctx, &mut BufTable::default(), first_arg)
            .device()
            .to_string();
        let dev = device(&dev_name);
        let gt = crate::engine::prof::enabled().then(std::time::Instant::now);
        let prepared = prepare_program(ctx, ast, &dev, cache);
        if let Some(t) = gt {
            crate::engine::prof::add("codegen.prepare", t.elapsed().as_secs_f64());
        }
        match prepared {
            Prepared::Ready(art) => {
                ready.insert(c.id(), bind_program(ctx, art));
            }
            Prepared::Compile(p) => pending.push((c.id(), *p)),
        }
    }
    // Phase 2: batch-compile per device (NVRTC parallelizes internally).
    if !pending.is_empty() {
        let mut groups: Vec<(Rc<crate::runtime::device::Compiled>, Vec<usize>)> = Vec::new();
        for (i, (_, p)) in pending.iter().enumerate() {
            if let Some(g) = groups.iter_mut().find(|(d, _)| Rc::ptr_eq(d, &p.dev)) {
                g.1.push(i);
            } else {
                groups.push((p.dev.clone(), vec![i]));
            }
        }
        let mut libs: Vec<Option<Vec<u8>>> = (0..pending.len()).map(|_| None).collect();
        for (dev, idxs) in &groups {
            let srcs: Vec<String> = idxs
                .iter()
                .map(|&i| pending[i].1.src_text.clone())
                .collect();
            let ct = crate::engine::prof::enabled().then(std::time::Instant::now);
            let compiled = dev.compiler.compile_batch(&srcs);
            if let Some(t) = ct {
                crate::engine::prof::add("compile.batch", t.elapsed().as_secs_f64());
            }
            for (i, lib) in idxs.iter().copied().zip(compiled) {
                libs[i] = Some(lib);
            }
        }
        // Phase 3: build the PROGRAM/ELF nodes (serially, needs the arena).
        for (i, (cid, p)) in pending.into_iter().enumerate() {
            let art = finish_program(ctx, p, libs[i].take().unwrap(), cache);
            ready.insert(cid, bind_program(ctx, art));
        }
    }
    let mut replaced = false;
    let mut new_calls: Vec<UopId> = Vec::with_capacity(calls.len());
    let mut progs: HashMap<u32, Rc<CompiledProg>> = HashMap::new();
    for c in &calls {
        if let Some(cp) = ready.get(&c.id()).cloned() {
            let mut new_srcs = vec![cp.uop.clone()];
            new_srcs.extend(ctx.srcs(c)[1..].iter().cloned());
            let new_call = ctx.uop(
                Ops::Call,
                Some(ctx.dt_of(c)),
                new_srcs,
                ctx.arg_of(c).clone(),
            );
            // Two programs with the same CALL id means the PROGRAM identity
            // collided (two kernels whose `ProgramInfo` matches but whose
            // source hash should have differed): the later insert would
            // silently replace the earlier kernel. Catch it in debug builds
            // instead of returning wrong numerics.
            #[cfg(debug_assertions)]
            if let Some(prev) = progs.get(&new_call.id())
                && prev.elf_key != cp.elf_key
            {
                panic!(
                    "TGERR: CALL {} mapped to two programs ({:016x} and {:016x}, {})",
                    new_call.id(),
                    prev.elf_key,
                    cp.elf_key,
                    cp.pi.name
                );
            }
            progs.insert(new_call.id(), cp);
            new_calls.push(new_call);
            replaced = true;
        } else {
            new_calls.push(c.clone());
        }
    }
    let lin = if replaced {
        ctx.uop(Ops::Linear, Some(crate::dtype::VOID), new_calls, Arg::None)
    } else {
        linear
    };
    (lin, progs)
}

/// [`program_info_from_sink`] over an explicit linear body.
///
/// The ELF signature is derived from the linear ops (`signature_from_linear`), so
/// `globals` must come from the same traversal: `pm_linearize_cleanups` can
/// introduce/replace PARAMs that the SINK toposort does not contain, which made
/// a kernel created after `split_kernels` launch with more signature slots than
/// `bufs` entries.
fn program_info_from_list(ctx: &mut UOpCtx, sink: UopId, lst: &[UopId]) -> ProgramInfo {
    let mut pi = program_info_from_sink(ctx, sink);
    for u in lst {
        match ctx.op_of(u) {
            Ops::Param => {
                let Arg::Param(p) = ctx.arg_of(u) else {
                    continue;
                };
                if p.addrspace == Some(crate::dtype::AddrSpace::Alu) {
                    if !pi.vars.contains(&p.slot) {
                        pi.vars.push(p.slot);
                    }
                } else if !pi.globals.contains(&p.slot) {
                    pi.globals.push(p.slot);
                }
            }
            Ops::Store | Ops::Load => {
                let s0 = ctx.srcs(u)[0].clone();
                if let Some(buf) = buf_param_of(ctx, s0)
                    && let Arg::Param(p) = ctx.arg_of(&buf)
                    && p.addrspace != Some(crate::dtype::AddrSpace::Alu)
                {
                    let list = if ctx.op_of(u) == Ops::Store {
                        &mut pi.outs
                    } else {
                        &mut pi.ins
                    };
                    if !list.contains(&p.slot) {
                        list.push(p.slot);
                    }
                }
            }
            _ => {}
        }
    }
    pi.vars.sort_unstable();
    pi.vars.dedup();
    pi.globals.sort_unstable();
    pi.globals.dedup();
    pi.outs.sort_unstable();
    pi.outs.dedup();
    pi.ins.sort_unstable();
    pi.ins.dedup();
    pi
}

/// `resolve_params` (realize.py:157) for the non-jit path: call args pass
/// through (PARAM slots only appear in jit re-runs).
fn resolve_params(ctx: &UOpCtx, call: UopId) -> Vec<UopId> {
    ctx.srcs(&call)[1..].to_vec()
}

/// Copy `src` into `dest` through the backend allocators (host bounce for a
/// real cross-device copy, shared host windows memcpy directly).
///
/// Callers that bind stable buffers (the ONNX plan's inputs, `exec_copy`) use
/// this directly so a per-step input does not rebuild + re-schedule a STORE
/// graph.
pub(crate) fn copy_buffer(
    dest: &crate::runtime::buffer::Buffer,
    src: &crate::runtime::buffer::Buffer,
) {
    // Empty storage has nothing to move (and the backend handle may be the
    // device-agnostic `ZeroOpaque`, which a CUDA copyout cannot downcast).
    if dest.nbytes() == 0 && src.nbytes() == 0 {
        return;
    }
    let dest_dev = device(dest.device());
    let src_dev = device(src.device());
    dest.ensure_allocated(&dest_dev);
    src.ensure_allocated(&src_dev);
    let d = dest.get_buf(&dest_dev);
    let s = src.get_buf(&src_dev);
    // Device names are not always canonical (`CUDA` vs `CUDA:0`), so compare
    // the canonical form: a false mismatch turns every copy into a host bounce.
    let same_dev = crate::runtime::device::canonicalize_device_name(dest.device())
        == crate::runtime::device::canonicalize_device_name(src.device());
    if same_dev {
        crate::engine::prof::count("copy.d2d");
        dest_dev.allocator._copy_into(&*d, &*s);
        return;
    }
    crate::engine::prof::count("copy.bounce");
    let mut tmp = vec![0u8; s.size()];
    src_dev.allocator._copyout(&mut tmp, &*s);
    dest_dev.allocator._copyin(&*d, &tmp);
}

/// `exec_copy` (realize.py:168) — dest/src engine buffers.
fn exec_copy(ctx: &mut UOpCtx, t: &mut BufTable, call: UopId) {
    let resolved = resolve_params(ctx, call);
    assert!(resolved.len() >= 2, "TGERR: copy call args");
    let dest = buffer_of(ctx, t, (resolved[0]).clone());
    let src = buffer_of(ctx, t, (resolved[1]).clone());
    copy_buffer(&dest, &src);
}

/// `exec_kernel` (realize.py:180) — launch the PROGRAM through the device.
fn exec_kernel(
    ctx: &mut UOpCtx,
    t: &mut BufTable,
    call: UopId,
    cp: &Rc<CompiledProg>,
    var_vals: &HashMap<String, i64>,
) -> Option<Rc<std::cell::RefCell<dyn crate::runtime::device::Prog>>> {
    let prof = crate::engine::prof::enabled();
    let t0 = prof.then(std::time::Instant::now);
    let resolved = resolve_params(ctx, call);
    // A zero-element output means the kernel's global grid has a zero extent:
    // there is nothing to run (and no buffer to bind).
    let (gs0, _) = cp.pi.launch_dims(var_vals);
    if gs0.contains(&0) {
        crate::engine::prof::count("kx.skip_empty");
        return None;
    }
    // device from the first global arg (python: to_tuple(call.src[1].device))
    let g0 = *cp.pi.globals.first().unwrap_or(&0) as usize;
    let dev_name = buffer_of(ctx, t, (resolved[g0]).clone())
        .device()
        .to_string();
    let dev = device(&dev_name);
    let t1 = prof.then(std::time::Instant::now);
    // `bufs` is indexed by **buffer slot**, not position (tinygrad's `bufs[slot]`
    // contract): a kernel need not use every buffer in the graph, so the used
    // slots can have gaps (`globals = [0..9, 11]`). Build a slot-indexed vec;
    // its length `max_slot+1` is also exactly `paramarg_start`, the offset used
    // for runtime variable (val) args.
    let max_slot = cp.pi.globals.iter().copied().max().unwrap_or(-1);
    let mut by_slot: Vec<Option<OpaqueView>> = vec![None; (max_slot + 1) as usize];
    for &g in &cp.pi.globals {
        let b = buffer_of(ctx, t, (resolved[g as usize]).clone());
        b.ensure_allocated(&dev);
        by_slot[g as usize] = Some(b.get_buf(&dev));
    }
    // Gap slots are never referenced by the kernel signature; fill them with a
    // clone of a live view to keep the vec dense.
    let fill = by_slot.iter().flatten().next().cloned();
    let bufs: Vec<OpaqueView> = by_slot
        .into_iter()
        .map(|s| {
            s.or_else(|| fill.clone())
                .expect("TGERR: kernel has no buffers")
        })
        .collect();
    let t2 = prof.then(std::time::Instant::now);
    // Per-kernel timing for host-executed backends (the CUDA path has its own
    // stream-synchronised profiler). For CUDA library GEMMs the backend prints
    // `KPROF host_gemm` itself under KPROF (cuBLAS is asynchronous, so only that
    // row carries GPU time); without KPROF, `kx.host` is submission time.
    let kprof = crate::engine::prof::kprof()
        && matches!(dev_name.as_str(), "RUST" | "CC" | "RAYON" | "INTERP" | "CPU");
    if let Some(host) = &cp.host {
        let exec = dev.host_exec.borrow();
        let f = exec.as_ref().unwrap_or_else(|| {
            panic!(
                "TGERR: device {} has no host-op dispatcher for {}",
                dev_name, host.tag
            )
        });
        let tk = kprof.then(std::time::Instant::now);
        f(&bufs, host);
        if let Some(tk) = tk {
            // Key by program content: two distinct kernels can share a name
            // (the name encodes the loop structure), which made aggregate
            // profiles misattribute time.
            eprintln!(
                "KPROF\t{}\t{:.6}\t{:016x}",
                host.tag,
                tk.elapsed().as_secs_f64(),
                cp.elf_key
            );
        }
        if let Some(a) = t0 {
            use crate::engine::prof::add;
            add("kx.host", a.elapsed().as_secs_f64());
        }
        return None;
    }
    let rt = dev.runtime_keyed(cp.elf_key, &cp.elf);
    let t3 = prof.then(std::time::Instant::now);
    let (gs, ls) = cp.pi.launch_dims(var_vals);
    let tk = kprof.then(std::time::Instant::now);
    rt.borrow_mut()
        .call(&bufs, gs, ls, &cp.pi.vals(var_vals), false);
    if let Some(tk) = tk {
        // Key by program content: two distinct kernels can share a name (the
        // name encodes the loop structure), which made aggregate profiles
        // misattribute time.
        eprintln!(
            "KPROF\t{}\t{:.6}\t{:016x}",
            crate::renderer::cstyle::to_function_name_pub(&cp.pi.name),
            tk.elapsed().as_secs_f64(),
            cp.elf_key
        );
    }
    if let (Some(a), Some(b), Some(c), Some(d)) = (t0, t1, t2, t3) {
        use crate::engine::prof::add;
        add("kx.resolve_dev", b.duration_since(a).as_secs_f64());
        add("kx.buffers", c.duration_since(b).as_secs_f64());
        add("kx.runtime", d.duration_since(c).as_secs_f64());
        add("kx.launch", d.elapsed().as_secs_f64());
    }
    Some(rt)
}

/// A lowered+compiled LINEAR (tinygrad `jit_lower`): every SINK-ast CALL swapped
/// for a compiled PROGRAM, plus the per-CALL [`CompiledProg`]. The JIT stores
/// this so a replay executes directly instead of re-running `compile_linear`
/// (which re-hashes every call's AST on each step).
pub struct CompiledLinear {
    /// The LINEAR uop with CALLs swapped for compiled PROGRAMs.
    pub line: UopId,
    /// Compiled programs keyed by CALL slot.
    pub progs: HashMap<u32, Rc<CompiledProg>>,
}

/// Lower + compile a planned LINEAR once, returning the compiled form.
pub fn compile_linear_cached(
    ctx: &mut UOpCtx,
    linear: UopId,
    cache: &mut ProgCache,
) -> CompiledLinear {
    let (line, progs) = compile_linear(ctx, linear, cache);
    CompiledLinear { line, progs }
}

/// Execute an already-compiled LINEAR (the exec half of `run_linear`).
pub fn exec_linear(
    ctx: &mut UOpCtx,
    t: &mut BufTable,
    c: &CompiledLinear,
    var_vals: &HashMap<String, i64>,
) {
    let calls = ctx.srcs(&c.line).to_vec();
    let whole = crate::engine::prof::enabled().then(std::time::Instant::now);
    let mut runtimes: Vec<Rc<std::cell::RefCell<dyn crate::runtime::device::Prog>>> = Vec::new();
    for call in &calls {
        let ast = &ctx.srcs(call)[0].clone();
        match ctx.op_of(ast) {
            Ops::Copy => {
                crate::engine::prof::count("exec.copy");
                let timer = crate::engine::prof::enabled().then(std::time::Instant::now);
                exec_copy(ctx, t, call.clone());
                if let Some(tr) = timer {
                    crate::engine::prof::add("exec.copy.secs", tr.elapsed().as_secs_f64());
                }
            }
            Ops::Program => {
                let cp = c
                    .progs
                    .get(&call.id())
                    .expect("TGERR: exec_linear missing CompiledProg")
                    .clone();
                let timer = crate::engine::prof::enabled().then(std::time::Instant::now);
                if let Some(rt) = exec_kernel(ctx, t, call.clone(), &cp, var_vals)
                    && !runtimes.iter().any(|r| Rc::ptr_eq(r, &rt))
                {
                    runtimes.push(rt);
                }
                if let Some(tr) = timer {
                    crate::engine::prof::add("exec.kernel", tr.elapsed().as_secs_f64());
                }
            }
            other => panic!("TGERR: exec_linear call ast op {other:?}"),
        }
    }
    // Let a batching backend submit what it recorded for this linear. The
    // Vulkan backend keeps one command buffer open across consecutive kernels;
    // holding it while the host builds the next graph would idle the GPU, so the
    // batch is closed at the linear boundary.
    for rt in &runtimes {
        if let Ok(mut p) = rt.try_borrow_mut() {
            p.flush();
        }
    }
    if let Some(t) = whole {
        crate::engine::prof::add("exec.linear", t.elapsed().as_secs_f64());
    }
}

/// `run_linear` (realize.py:315) — compile then execute every call.
///
/// Returns the compiled form so a caller can keep it (the JIT captures the same
/// `Rc` instead of lowering the planned LINEAR a second time).
pub fn run_linear(
    ctx: &mut UOpCtx,
    linear: UopId,
    t: &mut BufTable,
    var_vals: &HashMap<String, i64>,
    cache: &mut ProgCache,
) -> Rc<CompiledLinear> {
    let compiled = Rc::new(compile_linear_cached(ctx, linear, cache));
    exec_linear(ctx, t, &compiled, var_vals);
    compiled
}

// ---------------- Tensor-level realize ----------------

/// python `_buffer()` target normalization: a device-less (virtual) or view
/// tensor is made real via contiguous + clone to the default device before
/// realizing. Shared by the single- and multi-root paths.
fn materialize_target(ctx: &mut UOpCtx, tensor_uop: UopId) -> UopId {
    let is_view = crate::uop::group::in_(crate::uop::group::MOVEMENT, ctx.op_of(&tensor_uop));
    if crate::schedule::indexing::device_of(ctx, tensor_uop.clone()).is_none()
        || crate::dtype::is_weak(ctx.dt_of(&tensor_uop))
        || is_view
    {
        let dev = crate::schedule::indexing::device_of(ctx, tensor_uop.clone())
            .map(|d| match d {
                crate::uop::arg::DeviceSpec::Single(s) => s,
                crate::uop::arg::DeviceSpec::Multi(v) => v[0].clone(),
            })
            .unwrap_or_else(|| "PYTHON".to_string());
        let cont = ctx.uop(
            Ops::Contiguous,
            Some(ctx.dt_of(&tensor_uop)),
            vec![tensor_uop],
            Arg::None,
        );
        crate::tensor::creation::copy_to_device(ctx, cont, &dev)
    } else {
        tensor_uop
    }
}

/// Whether the uop's (all-int) shape has a zero dimension. Such a tensor has no
/// elements: there is no grid to launch, the buffer is zero bytes, and the
/// regular callify/buffer-map path has no buffer leaf for it.
fn is_empty_uop(ctx: &mut UOpCtx, u: &UopId) -> bool {
    ctx.shape(u)
        .ok()
        .flatten()
        .is_some_and(|shape| {
            shape.iter().all(|d| matches!(d, crate::uop::sint::SVal::I(_)))
                && shape
                    .iter()
                    .map(|d| d.clone().as_i128_or_panic())
                    .product::<i128>()
                    == 0
        })
}

/// The empty tensor's storage and its realized leaf (no schedule).
fn realize_empty(
    ctx: &mut UOpCtx,
    t: &mut BufTable,
    u: &UopId,
) -> (crate::runtime::buffer::Buffer, UopId) {
    let dev = crate::schedule::indexing::device_of(ctx, u.clone())
        .and_then(|d| match d {
            crate::uop::arg::DeviceSpec::Single(s) => Some(s),
            crate::uop::arg::DeviceSpec::Multi(v) => v.first().cloned(),
        })
        .or_else(|| t.device().map(str::to_string))
        .unwrap_or_else(|| "PYTHON".to_string());
    let dt = ctx.dt_of(u);
    let b = crate::runtime::buffer::Buffer::new_base(&dev, 0, dt);
    let leaf = buffer_leaf(ctx, t, &b, u);
    (b, leaf)
}

/// `Tensor.realize(*tensors)` (tensor.py): schedule every root into **one** SINK,
/// run the resulting linear once, and return each root's final storage buffer.
/// This is the co-realization tinygrad uses to fold a loss and its optimizer
/// updates into a single schedule/launch (see `Optimizer.schedule_step`).
pub fn realize_many(
    ctx: &mut UOpCtx,
    tensor_uops: &[UopId],
    t: &mut BufTable,
    cache: &mut ProgCache,
    mut capture: Option<&mut Vec<crate::engine::session::CaptureEntry>>,
) -> (Vec<crate::runtime::buffer::Buffer>, Vec<UopId>) {
    // Drop buffers no live caller still references (bounded across repeated steps).
    t.prune();
    // Same device fallback as the single-root path (see `realize_tensor`).
    if let Some(crate::uop::arg::DeviceSpec::Single(s)) = tensor_uops
        .iter()
        .find_map(|u| crate::schedule::indexing::device_of(ctx, u.clone()))
    {
        t.set_device(Some(s));
    }
    let prof = crate::engine::prof::enabled();
    let t0 = prof.then(std::time::Instant::now);
    let mut targets: Vec<UopId> = Vec::with_capacity(tensor_uops.len());
    for u in tensor_uops {
        let m = materialize_target(ctx, u.clone());
        targets.push(crate::tensor::indexing_fast::lower_gathers(ctx, m));
    }
    if targets.iter().any(|u| is_empty_uop(ctx, u)) {
        // An empty root has no scheduled buffer leaf; realize each target on
        // its own (the empty ones shortcut to zero storage).
        let mut bufs = Vec::with_capacity(targets.len());
        let mut leaves = Vec::with_capacity(targets.len());
        for target in targets {
            let (b, u) = realize_tensor(ctx, target, t, cache, capture.as_deref_mut());
            bufs.push(b);
            leaves.push(u);
        }
        return (bufs, leaves);
    }
    if targets.len() == 1 {
        let (b, u) = realize_tensor(ctx, targets.into_iter().next().unwrap(), t, cache, capture);
        return (vec![b], vec![u]);
    }
    let t1 = prof.then(std::time::Instant::now);
    let sink = crate::tensor::sink(ctx, targets.clone());
    let (call, buffer_map) = crate::tensor::callify::transform_to_call(ctx, sink);
    let t2 = prof.then(std::time::Instant::now);
    let (linear, planned, _held) = crate::schedule::sched::create_linear_with_vars(ctx, call);
    let _ = linear;
    let t3 = prof.then(std::time::Instant::now);
    // Compile once, capture that exact object, then execute it: the JIT replays
    // the compiled LINEAR instead of lowering the planned one again.
    let compiled = Rc::new(compile_linear_cached(ctx, planned, cache));
    if let Some(c) = capture.as_mut() {
        c.push(crate::engine::session::CaptureEntry::Linear(
            compiled.clone(),
        ));
    }
    exec_linear(ctx, t, &compiled, &HashMap::new());
    if let (Some(a), Some(b), Some(c), Some(d)) = (t0, t1, t2, t3) {
        use crate::engine::prof::add;
        add("realize.materialize", b.duration_since(a).as_secs_f64());
        add("realize.callify", c.duration_since(b).as_secs_f64());
        add("realize.schedule", d.duration_since(c).as_secs_f64());
        add("realize.run", d.elapsed().as_secs_f64());
        add("realize.total", a.elapsed().as_secs_f64());
    }
    // python `_apply_map_to_tensors`: each tensor's uop becomes its final storage
    // form after the schedule — a leaf aliasing that allocation. Optimizer
    // co-realization can have hundreds of roots, where the linear scan is
    // quadratic; build a lookup once above a small threshold.
    let buffer_lookup: Option<HashMap<UopId, UopId>> =
        (targets.len() > 8).then(|| buffer_map.iter().cloned().collect());
    let mut bufs = Vec::with_capacity(targets.len());
    let mut leaves = Vec::with_capacity(targets.len());
    for (i, target) in targets.iter().enumerate() {
        let f = match &buffer_lookup {
            Some(m) => m.get(target).cloned(),
            None => buffer_map
                .iter()
                .find(|(a, _)| a == target)
                .map(|(_, v)| v.clone()),
        }
        .unwrap_or_else(|| target.clone());
        let b = buffer_of(ctx, t, f);
        let leaf = buffer_leaf(ctx, t, &b, &tensor_uops[i]);
        bufs.push(b);
        leaves.push(leaf);
    }
    (bufs, leaves)
}

/// Build a plain device-buffer leaf that aliases the realized `b`, for the tensor
/// `like` (its shape/dtype) — tinygrad's realized tensor uop is a
/// `RESHAPE(BUFFER)` reading the allocation. No data moves.
pub(crate) fn buffer_leaf(
    ctx: &mut UOpCtx,
    t: &mut BufTable,
    b: &crate::runtime::buffer::Buffer,
    like: &UopId,
) -> UopId {
    let shape = ctx.shape(like).ok().flatten().unwrap_or_default();
    let dt = ctx.dt_of(like);
    let dev = b.device().to_string();
    // An empty product is 1 (a scalar); a zero dim makes it 0, which must stay
    // 0 so the leaf buffer matches the empty tensor's storage.
    let numel: i128 = shape
        .iter()
        .map(|s| s.clone().as_i64().unwrap_or(1) as i128)
        .product::<i128>();
    let buf =
        crate::tensor::creation::new_buffer(ctx, &dev, crate::uop::sint::SVal::I(numel), dt, None);
    t.alias(buf.id(), b);
    // tinygrad's process-global `buffers` table: keep the allocation reachable
    // from the buffer leaf so another session can alias it instead of creating
    // an uninitialized base for the same uop id.
    *buf.realized_buffer.borrow_mut() = Some(b.clone());
    crate::tensor::movement::reshape(ctx, buf, &shape)
}

/// Schedule + run one tensor (python `Tensor.realize` path). Returns the
/// tensor's realized buffer and the storage uop the tensor becomes.
pub fn realize_tensor(
    ctx: &mut UOpCtx,
    tensor_uop: UopId,
    t: &mut BufTable,
    cache: &mut ProgCache,
    capture: Option<&mut Vec<crate::engine::session::CaptureEntry>>,
) -> (crate::runtime::buffer::Buffer, UopId) {
    // Drop buffers no live caller still references (bounded across repeated steps).
    t.prune();
    // Device-less BUFFER uops inherit the realized graph's device instead of
    // the process default (which may be a stale probe result).
    if let Some(crate::uop::arg::DeviceSpec::Single(s)) =
        crate::schedule::indexing::device_of(ctx, tensor_uop.clone())
    {
        t.set_device(Some(s));
    }
    let materialized = materialize_target(ctx, tensor_uop.clone());
    let target = crate::tensor::indexing_fast::lower_gathers(ctx, materialized);
    if is_empty_uop(ctx, &target) {
        return realize_empty(ctx, t, &tensor_uop);
    }
    let sink = crate::tensor::sink(ctx, vec![target.clone()]);
    let (call, buffer_map) = crate::tensor::callify::transform_to_call(ctx, sink);
    let (linear, planned, _held) = crate::schedule::sched::create_linear_with_vars(ctx, call);
    let _ = linear;
    // Compile once, capture that exact object, then execute it (see realize_many).
    let compiled = Rc::new(compile_linear_cached(ctx, planned, cache));
    if let Some(c) = capture {
        c.push(crate::engine::session::CaptureEntry::Linear(
            compiled.clone(),
        ));
    }
    exec_linear(ctx, t, &compiled, &HashMap::new());
    // python `_apply_map_to_tensors`: the tensor's uop becomes its final
    // storage form after the schedule — that is the buffer the kernel wrote.
    let final_uop = buffer_map
        .iter()
        .find(|(a, _)| *a == target)
        .map(|(_, v)| v.clone())
        .unwrap_or(target);
    let b = buffer_of(ctx, t, final_uop);
    let leaf = buffer_leaf(ctx, t, &b, &tensor_uop);
    (b, leaf)
}

/// Read a realized buffer's flat values (python `_buffer().as_memoryview()`).
pub fn buffer_values(b: &crate::runtime::buffer::Buffer) -> Vec<f64> {
    let dev = device(b.device());
    b.ensure_allocated(&dev);
    let o = b.get_buf(&dev);
    let bytes = dev.copyout(&*o);
    let isz = b.dtype.itemsize();
    (0..b.size)
        .map(|i| {
            crate::runtime::interp::from_storage_scalar(&bytes[i * isz..(i + 1) * isz], b.dtype)
        })
        .collect()
}

/// Read a realized buffer's raw storage bytes at its own dtype (python
/// `_buffer()` copyout).
pub fn buffer_bytes(b: &crate::runtime::buffer::Buffer) -> Vec<u8> {
    let dev = device(b.device());
    b.ensure_allocated(&dev);
    let o = b.get_buf(&dev);
    dev.copyout(&*o)
}

/// Write raw bytes into a realized buffer's storage in place (the copy half of
/// `Tensor.assign`, device.py `_copyin`). `data` must match the buffer's byte
/// length.
pub fn buffer_copyin(b: &crate::runtime::buffer::Buffer, data: &[u8]) {
    assert_eq!(data.len(), b.nbytes(), "TGERR: assign size mismatch");
    let dev = device(b.device());
    b.ensure_allocated(&dev);
    let o = b.get_buf(&dev);
    dev.copyin_to(&*o, data);
}

/// Copy `src`'s bytes into `dst`'s storage (the copy half of `Tensor.assign`).
/// On the same device this is a **direct buffer-to-buffer copy** (OpenCL
/// `clEnqueueCopyBuffer`; host memory copied window-to-window) — no host
/// round-trip. Across devices it falls back to `buffer_bytes` + `buffer_copyin`
/// (copyout on `src`'s device, copyin on `dst`'s), since the two opaques live on
/// different allocators. `dst` and `src` must have the same byte length.
pub fn buffer_copy_into(
    dst: &crate::runtime::buffer::Buffer,
    src: &crate::runtime::buffer::Buffer,
) {
    use crate::runtime::device::canonicalize_device_name;
    assert_eq!(dst.nbytes(), src.nbytes(), "TGERR: assign size mismatch");
    if canonicalize_device_name(dst.device()) == canonicalize_device_name(src.device()) {
        let dev = device(dst.device());
        let d = dst.get_buf(&dev);
        let s = src.get_buf(&dev);
        dev.copy_into(&*d, &*s);
    } else {
        buffer_copyin(dst, &buffer_bytes(src));
    }
}

/// Read a realized tensor's flat values (python `_buffer().as_memoryview()`).
pub fn tensor_values(
    ctx: &mut UOpCtx,
    tensor_uop: UopId,
    t: &mut BufTable,
    cache: &mut ProgCache,
) -> Vec<f64> {
    buffer_values(&realize_tensor(ctx, tensor_uop, t, cache, None).0)
}

/// Read a realized tensor's raw storage bytes at its own dtype (python
/// `_buffer()` copyout). `Tensor::to_bytes`/`to_list` build on this so typed
/// read-out never round-trips through `f64`.
pub fn tensor_bytes(
    ctx: &mut UOpCtx,
    tensor_uop: UopId,
    t: &mut BufTable,
    cache: &mut ProgCache,
) -> Vec<u8> {
    buffer_bytes(&realize_tensor(ctx, tensor_uop, t, cache, None).0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pi() -> ProgramInfo {
        ProgramInfo {
            name: "E_4".into(),
            global_size: vec![4, 1, 1],
            local_size: Some(vec![4, 1, 1]),
            vars: vec![],
            globals: vec![0, 1],
            outs: vec![0],
            ins: vec![1],
        }
    }

    /// A program re-created from a cache must keep a distinguishing PROGRAM
    /// node. Two kernels can share `ProgramInfo` (the name only encodes the loop
    /// structure) while their sources differ; if the PROGRAM node interned to a
    /// single uop, the `CALL(program, args)`s would collide too and the second
    /// kernel would silently run the first one's code. This is the regression
    /// behind "the second output read from a shared lazy graph is wrong".
    #[test]
    fn cached_programs_keep_their_identity() {
        let mut ctx = UOpCtx::new();
        let pi = test_pi();
        let art = |source: &str| {
            std::rc::Rc::new(ProgramArtifacts {
                pi: pi.clone(),
                elf: std::rc::Rc::new(TinyElf {
                    lib: source.as_bytes().to_vec(),
                    name: "k".into(),
                    signature: Vec::new(),
                }),
                source: source.to_string(),
                elf_key: source_id(source),
                host: None,
            })
        };
        let a = bind_program(&mut ctx, art("kernel A"));
        let b = bind_program(&mut ctx, art("kernel B"));
        assert_ne!(
            a.uop.id(),
            b.uop.id(),
            "same ProgramInfo with a different source must not intern"
        );
        let a2 = bind_program(&mut ctx, art("kernel A"));
        assert_eq!(a.uop.id(), a2.uop.id(), "the same program must intern");

        let buf = crate::tensor::creation::new_buffer(
            &mut ctx,
            "CPU",
            crate::uop::sint::SVal::I(4),
            crate::dtype::FLOAT32,
            None,
        );
        let call_a = ctx.uop(
            Ops::Call,
            Some(crate::dtype::VOID),
            vec![a.uop.clone(), buf.clone()],
            Arg::None,
        );
        let call_b = ctx.uop(
            Ops::Call,
            Some(crate::dtype::VOID),
            vec![b.uop.clone(), buf],
            Arg::None,
        );
        assert_ne!(
            call_a.id(),
            call_b.id(),
            "distinct programs on the same buffer must not share a CALL"
        );
    }

    /// A named symbolic variable never gets a kernel slot in this port (there is
    /// no `var_vals` binding). It used to leak through as `p-1`, which rendered
    /// an uncompilable argument on the native backends and made INTERP read 0 —
    /// a silently wrong result on the reference backend. It must panic instead.
    #[test]
    #[should_panic(expected = "unbound symbolic variable")]
    fn unbound_symbolic_variable_is_rejected() {
        let mut ctx = UOpCtx::new();
        let v = ctx.variable(
            "n",
            crate::dtype::ConstVal::Int(1),
            crate::dtype::ConstVal::Int(16),
            crate::dtype::INT32,
            true,
        );
        let two = ctx.cint(2);
        let sink = ctx.mul(v, two);
        let _ = program_info_from_sink(&mut ctx, sink);
    }
}
