//! `runtime/ops_cuda.py` port — the CUDA driver-API backend (`cudarc` behind the
//! `backend_cuda` feature).
//!
//! `CUDADevice` = CudaCompiler (NVRTC source → PTX) + CudaAllocator
//! (`cuMemAlloc` under the LRU) + CudaProgram (`cuModuleLoadData` +
//! `cuModuleGetFunction` + `cuLaunchKernel`) over a `cudarc` context/stream.
//! Registers as "CUDA" through the same public seams
//! (`OpaqueT`/`BackendAllocator`/`Comp`/`Prog`/`UopRenderer` + `register_device`)
//! as the CL and interp backends. Mirrors tinygrad's `CUDAProgram` arg encoding:
//! global buffers are passed as `CUdeviceptr` (u64) values, image/uniform vars as
//! `c_int<bitsize>`.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PushKernelArg, result,
};
use cudarc::nvrtc::Ptx;

use crate::dtype::DTypeId;
use crate::renderer::{Renderer, UopRenderer};
use crate::runtime::buffer::OpaqueT;
use crate::runtime::device::{
    BackendAllocator, Comp, Compiled, LruAllocator, MemoryInfo, Prog, TinyElf, register_device,
};
use crate::uop::UopId;
use crate::uop::ctx::UOpCtx;

// ---------------- device inner ----------------

/// Number of host GEMMs dispatched through cuBLAS (diagnostics/tests).
pub static CUBLAS_GEMMS: AtomicUsize = AtomicUsize::new(0);
/// Number of host GEMMs whose bias(+ReLU) epilogue ran inside cuBLASLt
/// instead of the separate `autorust_epi_*` kernel.
pub static CUBLASLT_EPILOGUES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// SM version of the open device, as `major * 10 + minor` (86 for sm_86).
    /// `0` = not opened on this thread yet. Set by [`CudaInner::open`]; read by
    /// kernels that need to gate on an instruction-set generation.
    static ARCH_SM: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
    /// The device stream, for the benchmark-only synchronize hook below.
    static STREAM: std::cell::RefCell<Option<Arc<CudaStream>>> =
        const { std::cell::RefCell::new(None) };
}

/// Block until all queued work on the open CUDA stream finishes.
///
/// Benchmark seam only: launches are asynchronous, so timing a loop of them
/// without a host readback needs an explicit stream sync. No-op when CUDA has
/// not been opened on this thread.
pub fn synchronize() {
    if let Some(s) = STREAM.with(|s| s.borrow().clone()) {
        let _ = s.synchronize();
    }
}

/// SM version of the open CUDA device (`86` for `sm_86`), or `None` when the
/// backend is compiled out / no device is present.
///
/// Opens the device on first use, so callers can ask before any tensor exists.
/// Thread-local like the device registry itself.
pub fn arch_sm() -> Option<i64> {
    let v = ARCH_SM.with(|a| a.get());
    if v > 0 {
        return Some(v);
    }
    if !available() {
        return None;
    }
    let _ = crate::runtime::device::device("CUDA");
    let v = ARCH_SM.with(|a| a.get());
    (v > 0).then_some(v)
}

/// Whether the open device has warp-level tensor-core instructions usable by
/// our hand-written kernels (TF32 `mma` needs `sm_80`).
pub fn has_tensor_cores() -> bool {
    arch_sm().is_some_and(|sm| sm >= 80)
}

/// Bounded source→PTX cache (`CUDADevice.compiler.compile_cached`, CCACHE-based
/// upstream). FIFO-capped so a BEAM search can't grow it without bound.
struct CompileCache {
    map: HashMap<String, Vec<u8>>,
    order: VecDeque<String>,
    cap: usize,
}

impl CompileCache {
    fn new() -> CompileCache {
        let cap = crate::helpers::env::get("CUDA_COMPILE_CACHE")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024);
        CompileCache {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap,
        }
    }
    fn get(&self, src: &str) -> Option<Vec<u8>> {
        self.map.get(src).cloned()
    }
    fn put(&mut self, src: &str, lib: Vec<u8>) {
        if self.map.insert(src.to_string(), lib).is_none() {
            self.order.push_back(src.to_string());
        }
        while self.order.len() > self.cap {
            if let Some(k) = self.order.pop_front() {
                self.map.remove(&k);
            }
        }
    }
}

/// The CUDA context/stream pair shared by allocator, compiler and programs.
/// Host staging chunk for bulk copies. Pageable `cuMemcpy*` on this class of
/// card runs at ~0.3-0.8 GB/s; DMA from a pinned buffer reaches the PCIe rate.
/// One reusable buffer per thread bounds the pinned footprint to 64 MiB.
const PINNED_CHUNK: usize = 64 << 20;

thread_local! {
    static PINNED: RefCell<Option<(*mut std::ffi::c_void, usize)>> = const { RefCell::new(None) };
}

/// Run `f` with a pinned host buffer of at least `len` bytes.
fn with_pinned<R>(len: usize, f: impl FnOnce(*mut u8) -> R) -> R {
    PINNED.with(|cell| {
        let mut slot = cell.borrow_mut();
        let ptr = match *slot {
            Some((p, cap)) if cap >= len => p,
            _ => {
                if let Some((p, _)) = slot.take() {
                    unsafe {
                        result::free_host(p).ok();
                    }
                }
                let cap = len.next_power_of_two().max(1 << 20);
                let p = unsafe { result::malloc_host(cap, 0) }
                    .unwrap_or_else(|e| panic!("TGERR: cuMemHostAlloc: {e}"));
                *slot = Some((p, cap));
                p
            }
        };
        f(ptr as *mut u8)
    })
}

struct CudaInner {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    arch: String,
    #[allow(dead_code)]
    device_name: String,
    compile_cache: RefCell<CompileCache>,
    /// Lazily created cuBLAS handle bound to `stream` (host GEMM dispatch).
    cublas: RefCell<Option<crate::runtime::cublas::Handle>>,
    /// Cached bias-epilogue kernels keyed by dtype id.
    bias_kernels: RefCell<HashMap<u16, (Arc<CudaModule>, CudaFunction)>>,
}

impl CudaInner {
    /// python `CUDADevice.__init__`: open `device` ordinal, compute the SM arch.
    ///
    /// `CUDA` is ordinal 0; `CUDA:N` selects the N-th GPU.
    fn open(device: &str) -> CudaInner {
        let ordinal = device
            .split(':')
            .nth(1)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let ctx =
            CudaContext::new(ordinal).unwrap_or_else(|e| panic!("TGERR: cuInit/cuCtxCreate: {e}"));
        // The context is current on this thread now: validate cuBLAS's handle
        // before the scheduler can emit a host GEMM on it.
        crate::runtime::cublas::probe_current_context();
        let (major, minor) = ctx.compute_capability().unwrap_or((0, 0));
        let arch = format!("sm_{major}{minor}");
        // Normal device selection already ran `probe_device`; if CUDA was
        // requested directly, pin a driver-compatible NVRTC here before the
        // compiler is used for real kernels.
        if !crate::runtime::nvrtc::has_validated() || !crate::runtime::nvrtc::supports_arch(&arch) {
            validate_nvrtc(&ctx, &arch)
                .unwrap_or_else(|e| panic!("TGERR: NVRTC/PTX probe for {arch}: {e}"));
        }
        ARCH_SM.with(|a| a.set(((major * 10 + minor) as i64).max(0)));
        let device_name = ctx.name().unwrap_or_else(|_| "CUDA".to_string());
        eprintln!("CUDADevice: opening {device_name} ({arch})");
        let stream = ctx.default_stream();
        STREAM.with(|s| *s.borrow_mut() = Some(stream.clone()));
        CudaInner {
            ctx,
            stream,
            arch,
            device_name,
            compile_cache: RefCell::new(CompileCache::new()),
            cublas: RefCell::new(None),
            bias_kernels: RefCell::new(HashMap::new()),
        }
    }

    /// Compile (and cache) a one-off epilogue kernel.
    fn epilogue(&self, dtype: DTypeId) -> (Arc<CudaModule>, CudaFunction) {
        if let Some(k) = self.bias_kernels.borrow().get(&dtype.0) {
            return (k.0.clone(), k.1.clone());
        }
        // `C = (C + bias[col]) * scale[col] + residual[row, col]`, in place.
        // Any subset of the three can be disabled; the corresponding pointer is
        // then unused (we still pass `c` so the argument is never null).
        let (src, name) = match dtype {
            crate::dtype::FLOAT32 => (
                r#"
extern "C" __global__ void autorust_epi_f32(float* c, const float* b, const float* s, const float* r,
    long long total, long long n, long long m, long long stride_c,
    long long c_m, long long batch_inner, long long c_bo,
    long long c_off, long long b_off, long long s_off, long long r_off,
    int has_bias, int has_scale, int has_res, int has_relu, int bias_m, int scale_m, int bias_outside) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  long long col = i % n;
  long long row = (i / n) % m;
  long long bat = i / (n * m);
  long long bi = (batch_inner > 1) ? (bat % batch_inner) : 0;
  long long bo = (batch_inner > 1) ? (bat / batch_inner) : bat;
  long long c_outer = (batch_inner > 1) ? c_bo : stride_c;
  long long rel = bo * c_outer + bi * stride_c + row * c_m + col;
  long long ci = c_off + rel;
  float v = c[ci];
  if (bias_outside) {
    if (has_scale) v *= s[s_off + (scale_m ? row : col)];
    if (has_bias) v += b[b_off + (bias_m ? row : col)];
  } else {
    if (has_bias) v += b[b_off + (bias_m ? row : col)];
    if (has_scale) v *= s[s_off + (scale_m ? row : col)];
  }
  if (has_res) v += r[r_off + rel];
  if (has_relu && v < 0.0f) v = 0.0f;
  c[ci] = v;
}
"#,
                "autorust_epi_f32",
            ),
            crate::dtype::FLOAT16 => (
                r#"
#include <cuda_fp16.h>
extern "C" __global__ void autorust_epi_f16(__half* c, const __half* b, const __half* s, const __half* r,
    long long total, long long n, long long m, long long stride_c,
    long long c_m, long long batch_inner, long long c_bo,
    long long c_off, long long b_off, long long s_off, long long r_off,
    int has_bias, int has_scale, int has_res, int has_relu, int bias_m, int scale_m, int bias_outside) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  long long col = i % n;
  long long row = (i / n) % m;
  long long bat = i / (n * m);
  long long bi = (batch_inner > 1) ? (bat % batch_inner) : 0;
  long long bo = (batch_inner > 1) ? (bat / batch_inner) : bat;
  long long c_outer = (batch_inner > 1) ? c_bo : stride_c;
  long long rel = bo * c_outer + bi * stride_c + row * c_m + col;
  long long ci = c_off + rel;
  float v = __half2float(c[ci]);
  if (bias_outside) {
    if (has_scale) v *= __half2float(s[s_off + (scale_m ? row : col)]);
    if (has_bias) v += __half2float(b[b_off + (bias_m ? row : col)]);
  } else {
    if (has_bias) v += __half2float(b[b_off + (bias_m ? row : col)]);
    if (has_scale) v *= __half2float(s[s_off + (scale_m ? row : col)]);
  }
  if (has_res) v += __half2float(r[r_off + rel]);
  if (has_relu && v < 0.0f) v = 0.0f;
  c[ci] = __float2half(v);
}
"#,
                "autorust_epi_f16",
            ),
            crate::dtype::BFLOAT16 => (
                r#"
#include <cuda_bf16.h>
extern "C" __global__ void autorust_epi_bf16(__nv_bfloat16* c, const __nv_bfloat16* b, const __nv_bfloat16* s, const __nv_bfloat16* r,
    long long total, long long n, long long m, long long stride_c,
    long long c_m, long long batch_inner, long long c_bo,
    long long c_off, long long b_off, long long s_off, long long r_off,
    int has_bias, int has_scale, int has_res, int has_relu, int bias_m, int scale_m, int bias_outside) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  long long col = i % n;
  long long row = (i / n) % m;
  long long bat = i / (n * m);
  long long bi = (batch_inner > 1) ? (bat % batch_inner) : 0;
  long long bo = (batch_inner > 1) ? (bat / batch_inner) : bat;
  long long c_outer = (batch_inner > 1) ? c_bo : stride_c;
  long long rel = bo * c_outer + bi * stride_c + row * c_m + col;
  long long ci = c_off + rel;
  float v = __bfloat162float(c[ci]);
  if (bias_outside) {
    if (has_scale) v *= __bfloat162float(s[s_off + (scale_m ? row : col)]);
    if (has_bias) v += __bfloat162float(b[b_off + (bias_m ? row : col)]);
  } else {
    if (has_bias) v += __bfloat162float(b[b_off + (bias_m ? row : col)]);
    if (has_scale) v *= __bfloat162float(s[s_off + (scale_m ? row : col)]);
  }
  if (has_res) v += __bfloat162float(r[r_off + rel]);
  if (has_relu && v < 0.0f) v = 0.0f;
  c[ci] = __float2bfloat16(v);
}
"#,
                "autorust_epi_bf16",
            ),
            other => panic!("TGERR: unsupported epilogue dtype {other:?}"),
        };
        let ptx = crate::runtime::nvrtc::compile(src, &self.arch, &nvrtc_include_dirs())
            .unwrap_or_else(|e| panic!("TGERR: NVRTC epilogue compile: {e}"));
        let module = self
            .ctx
            .load_module(Ptx::from_src(String::from_utf8_lossy(&ptx).into_owned()))
            .unwrap_or_else(|e| panic!("TGERR: cuModuleLoadData epilogue: {e}"));
        let func = module
            .load_function(name)
            .unwrap_or_else(|e| panic!("TGERR: epilogue function {name}: {e}"));
        self.bias_kernels
            .borrow_mut()
            .insert(dtype.0, (module.clone(), func.clone()));
        (module, func)
    }

    /// Apply the fused epilogue in place over `C[batch, m, n]`.
    #[allow(clippy::too_many_arguments)]
    fn epilogue_apply(
        &self,
        dtype: DTypeId,
        c: u64,
        bias: Option<(u64, i64)>,
        scale: Option<(u64, i64)>,
        residual: Option<(u64, i64)>,
        batch: i64,
        m: i64,
        n: i64,
        stride_c: i64,
        c_m: i64,
        batch_inner: i64,
        c_bo: i64,
        c_off: i64,
        relu: bool,
        bias_m: bool,
        scale_m: bool,
        bias_outside: bool,
    ) {
        if bias.is_none() && scale.is_none() && residual.is_none() && !relu {
            return;
        }
        let total = batch.saturating_mul(m).saturating_mul(n);
        if total <= 0 {
            return;
        }
        let (_module, func) = self.epilogue(dtype);
        let b_ptr = bias.map(|x| x.0).unwrap_or(c);
        let s_ptr = scale.map(|x| x.0).unwrap_or(c);
        let r_ptr = residual.map(|x| x.0).unwrap_or(c);
        let (b_off, s_off, r_off) = (
            bias.map(|x| x.1).unwrap_or(0),
            scale.map(|x| x.1).unwrap_or(0),
            residual.map(|x| x.1).unwrap_or(0),
        );
        let (has_bias, has_scale, has_res) = (
            bias.is_some() as i32,
            scale.is_some() as i32,
            residual.is_some() as i32,
        );
        let has_relu = relu as i32;
        let has_bias_m = bias_m as i32;
        let has_scale_m = scale_m as i32;
        let has_bias_outside = bias_outside as i32;
        let cfg = LaunchConfig {
            grid_dim: (((total + 255) / 256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = self.stream.launch_builder(&func);
        args.arg(&c)
            .arg(&b_ptr)
            .arg(&s_ptr)
            .arg(&r_ptr)
            .arg(&total)
            .arg(&n)
            .arg(&m)
            .arg(&stride_c)
            .arg(&c_m)
            .arg(&batch_inner)
            .arg(&c_bo)
            .arg(&c_off)
            .arg(&b_off)
            .arg(&s_off)
            .arg(&r_off)
            .arg(&has_bias)
            .arg(&has_scale)
            .arg(&has_res)
            .arg(&has_relu)
            .arg(&has_bias_m)
            .arg(&has_scale_m)
            .arg(&has_bias_outside);
        unsafe { args.launch(cfg) }.unwrap_or_else(|e| panic!("TGERR: epilogue launch: {e}"));
    }

    /// Run a host GEMM on this device's stream. The descriptor is the
    /// `HostGemm` dataclass attached by the scheduler.
    fn host_gemm(
        &self,
        bufs: &[crate::runtime::buffer::OpaqueView],
        desc: &crate::uop::arg::DataArg,
    ) {
        use crate::schedule::host_gemm::HostGemm;
        let g = HostGemm::from_arg(&crate::uop::arg::Arg::Data(desc.clone()))
            .unwrap_or_else(|| panic!("TGERR: bad HostGemm descriptor"));
        // cuBLAS is asynchronous, so the realize loop's host timer would measure
        // only the submission. Under KPROF the stream is synchronized around the
        // call (like generated launches) so the row carries GPU time; the
        // epilogue kernel is inside the same bracket.
        let trace = kprof_enabled().then(|| {
            self.synchronize();
            std::time::Instant::now()
        });
        let elem = match g.dtype {
            crate::dtype::FLOAT32 => crate::runtime::cublas::Elem::F32,
            crate::dtype::FLOAT16 => crate::runtime::cublas::Elem::F16,
            crate::dtype::BFLOAT16 => crate::runtime::cublas::Elem::Bf16,
            other => panic!("TGERR: cublas unsupported dtype {other:?}"),
        };
        let isz = match elem {
            crate::runtime::cublas::Elem::F32 => 4i64,
            _ => 2,
        };
        let ptr = |slot: i64, off: i64| -> u64 {
            let o = cuda_of(&*bufs[slot as usize]);
            o.ptr() + (off * isz) as u64
        };
        let (a, b, c) = (
            ptr(g.a_slot, g.a_off),
            ptr(g.b_slot, g.b_off),
            ptr(g.c_slot, g.c_off),
        );
        // cuBLAS is column-major: compute C^T(n,m) = B^T (n,k) @ A^T (k,m), so
        // the cublas "A" operand is our B and the "B" operand is our A.
        let trans_a = g.b_k == 1;
        let trans_b = g.a_m == 1;
        let gemm = crate::runtime::cublas::GemmDesc {
            elem,
            trans_a,
            trans_b,
            m: g.n,
            n: g.m,
            k: g.k,
            lda: if trans_a { g.b_n } else { g.b_k },
            ldb: if trans_b { g.a_k } else { g.a_m },
            ldc: g.c_m,
            alpha: g.alpha,
            beta: 0.0,
        };
        self.ctx.bind_to_thread().ok();
        let mut handle = self.cublas.borrow_mut();
        if handle.is_none() {
            *handle = unsafe {
                crate::runtime::cublas::Handle::new(self.stream.cu_stream() as *mut std::ffi::c_void)
            };
        }
        let handle = handle
            .as_ref()
            .unwrap_or_else(|| panic!("TGERR: cuBLAS handle creation failed"));
        // Opt-in conv-only TF32: batched f32 im2col contractions with a
        // spatial n wide enough for the tensor-core path. The global
        // `AUTORUST_CUBLAS_TF32` still applies to every f32 GEMM.
        let conv_tf32 = crate::helpers::env::get("AUTORUST_CONV_TF32").is_some_and(|v| v != "0")
            && g.dtype == crate::dtype::FLOAT32
            && g.batch > 1
            && g.n >= 28;
        handle.set_math_mode(g.tf32 || conv_tf32);
        CUBLAS_GEMMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // A two-axis `(batch, head)` layout has no single cuBLAS batch stride.
        // cuBLAS can still run it as `outer` strided-batched calls over the inner
        // (contiguous) axis: outer slices sit a constant stride apart, and the
        // inner axis is uniformly strided, so every sub-call is a plain
        // `cublasSgemmStridedBatched`. `inner == 1` is the folded path.
        let inner = g.batch_inner.max(1);
        let outer = if inner > 1 { g.batch / inner } else { 1 };
        let (stride_a, stride_b) = if inner > 1 {
            (g.b_bi, g.a_bi)
        } else {
            (g.b_b, g.a_b)
        };
        // `acc` outer reduction slices accumulate into the same C: the first
        // overwrites (beta=0), the rest add (beta=1). A contiguous two-axis
        // reduction folds into one GEMM at extraction time; a strided one (the
        // weight-gradient shapes) is a sum of per-slice GEMMs.
        let acc = g.acc.max(1);
        // cuBLASLt can fuse a per-column bias and an optional ReLU. It cannot
        // express the per-column multiplicative scale or the elementwise
        // residual, so those keep the separate epilogue kernel; accumulation
        // (`acc > 1`) also stays out because the bias would be added per slice.
        let fuse_bias = acc == 1
            && g.bias_slot >= 0
            && g.scale_slot < 0
            && g.res_slot < 0
            && !g.bias_m
            && !g.scale_m
            && g.dtype == crate::dtype::FLOAT32
            && crate::runtime::cublas::lt_available();
        let bias_ptr = if fuse_bias {
            ptr(g.bias_slot, g.bias_off)
        } else {
            0
        };
        for s in 0..acc {
            let mut gemm = gemm;
            gemm.beta = if s == 0 { 0.0 } else { 1.0 };
            let (as_, bs_) = (
                a.wrapping_add((s * g.a_acc * isz) as u64),
                b.wrapping_add((s * g.b_acc * isz) as u64),
            );
            for o in 0..outer {
                let (oa, ob, oc) = if inner > 1 {
                    let c_outer = if g.c_bo != 0 { g.c_bo } else { inner * g.c_b };
                    (
                        as_.wrapping_add((o * g.a_b * isz) as u64),
                        bs_.wrapping_add((o * g.b_b * isz) as u64),
                        c.wrapping_add((o * c_outer * isz) as u64),
                    )
                } else {
                    (as_, bs_, c)
                };
                let batch = if inner > 1 { inner } else { g.batch };
                let rc = if fuse_bias {
                    CUBLASLT_EPILOGUES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::engine::prof::count("host_gemm.lt");
                    unsafe {
                        crate::runtime::cublas::gemm_bias_lt(
                            handle,
                            &gemm,
                            ob as *const std::ffi::c_void,
                            oa as *const std::ffi::c_void,
                            oc as *mut std::ffi::c_void,
                            bias_ptr as *const std::ffi::c_void,
                            batch,
                            stride_a,
                            stride_b,
                            g.c_b,
                            g.relu,
                        )
                    }
                } else {
                    unsafe {
                        crate::runtime::cublas::gemm(
                            handle,
                            &gemm,
                            ob as *const std::ffi::c_void,
                            oa as *const std::ffi::c_void,
                            oc as *mut std::ffi::c_void,
                            batch,
                            stride_a,
                            stride_b,
                            g.c_b,
                        )
                    }
                };
                if let Err(e) = rc {
                    panic!(
                        "TGERR: {e} (m={} n={} k={} batch={} inner={} outer={} acc={})",
                        g.m, g.n, g.k, g.batch, inner, outer, acc
                    );
                }
            }
        }
        let opt = |slot: i64, off: i64| -> Option<(u64, i64)> {
            if slot >= 0 {
                Some((ptr(slot, off), off))
            } else {
                None
            }
        };
        if !fuse_bias {
            self.epilogue_apply(
                g.dtype,
                c,
                opt(g.bias_slot, g.bias_off),
                opt(g.scale_slot, g.scale_off),
                opt(g.res_slot, g.res_off),
                g.batch,
                g.m,
                g.n,
                if g.batch > 1 { g.c_b } else { 0 },
                g.c_m,
                g.batch_inner,
                g.c_bo,
                g.c_off,
                g.relu,
                g.bias_m,
                g.scale_m,
                g.bias_outside,
            );
        }
        if let Some(t) = trace {
            self.synchronize();
            // Keyed by the shape/layout family, not the SSA kernel name: every
            // attention descriptor of one shape aggregates into one row.
            eprintln!(
                "KPROF\thost_gemm\t{:.6}\t{:016x}",
                t.elapsed().as_secs_f64(),
                crate::schedule::host_gemm::trace_key(&g)
            );
        }
    }

    fn synchronize(&self) {
        self.stream
            .synchronize()
            .unwrap_or_else(|e| panic!("TGERR: cuStreamSynchronize: {e}"));
    }
}

// ---------------- opaque ----------------

/// A `CUdeviceptr` window over a `cudarc` allocation (python: `CUdeviceptr_v2`).
struct CudaOpaque {
    /// The owning allocation. Kept alive for the window's lifetime.
    slice: Rc<CudaSlice<u8>>,
    /// Base device pointer of the allocation.
    base: u64,
    /// Byte offset of this window within the allocation (`Allocator._offset`).
    offset: usize,
    size: usize,
}

impl CudaOpaque {
    fn ptr(&self) -> u64 {
        self.base + self.offset as u64
    }
}

impl OpaqueT for CudaOpaque {
    fn size(&self) -> usize {
        self.size
    }
    fn storage_id(&self) -> usize {
        self.base as usize
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn cuda_of(o: &dyn OpaqueT) -> &CudaOpaque {
    o.as_any()
        .downcast_ref::<CudaOpaque>()
        .expect("TGERR: expected CUDA opaque")
}

// ---------------- allocator ----------------

struct CudaAllocator {
    inner: Rc<CudaInner>,
}

impl BackendAllocator for CudaAllocator {
    fn _alloc(&self, size: usize) -> Rc<dyn OpaqueT> {
        // `cuMemAlloc_v2`; uninitialized (tinygrad does not zero either).
        let slice = unsafe { self.inner.stream.alloc::<u8>(size) }
            .unwrap_or_else(|e| panic!("TGERR: cuMemAlloc_v2: {e}"));
        let base = {
            let (b, guard) = slice.device_ptr(&self.inner.stream);
            drop(guard);
            b
        };
        Rc::new(CudaOpaque {
            slice: Rc::new(slice),
            base,
            offset: 0,
            size,
        })
    }
    fn _free(&self, o: Rc<dyn OpaqueT>) {
        drop(o); // CudaSlice drop => cuMemFree_v2
    }
    fn _copyin(&self, dest: &dyn OpaqueT, src: &[u8]) {
        self.inner.ctx.bind_to_thread().ok();
        let dptr = cuda_of(dest).ptr();
        if src.is_empty() {
            return;
        }
        // The staged `Tensor::from_slice` bytes come from an ordinary Vec
        // (pageable); copy them through a pinned chunk and DMA asynchronously.
        // Small uploads keep the simple synchronous path.
        if src.len() <= (1 << 16) {
            unsafe { result::memcpy_htod_sync::<u8>(dptr, src) }
                .unwrap_or_else(|e| panic!("TGERR: cuMemcpyHtoD_v2: {e}"));
            return;
        }
        let stream = self.inner.stream.cu_stream();
        let t0 = std::time::Instant::now();
        for (i, chunk) in src.chunks(PINNED_CHUNK).enumerate() {
            let off = (i * PINNED_CHUNK) as u64;
            with_pinned(chunk.len(), |p| unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), p, chunk.len());
                result::memcpy_htod_async::<u8>(
                    dptr + off,
                    std::slice::from_raw_parts(p, chunk.len()),
                    stream,
                )
                .unwrap_or_else(|e| panic!("TGERR: cuMemcpyHtoDAsync_v2: {e}"));
            });
            self.inner.synchronize();
        }
        if crate::engine::prof::enabled() {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[copyin] {} MiB {dt:.3}s ({:.2} GB/s)",
                src.len() >> 20,
                src.len() as f64 / dt / 1e9
            );
        }
    }
    fn _copyout(&self, dest: &mut [u8], src: &dyn OpaqueT) {
        self.inner.ctx.bind_to_thread().ok();
        self.inner.synchronize();
        let sptr = cuda_of(src).ptr();
        if dest.is_empty() {
            return;
        }
        if dest.len() <= (1 << 16) {
            unsafe { result::memcpy_dtoh_sync::<u8>(dest, sptr) }
                .unwrap_or_else(|e| panic!("TGERR: cuMemcpyDtoH_v2: {e}"));
            return;
        }
        let stream = self.inner.stream.cu_stream();
        let t0 = std::time::Instant::now();
        for (i, chunk) in dest.chunks_mut(PINNED_CHUNK).enumerate() {
            let off = (i * PINNED_CHUNK) as u64;
            with_pinned(chunk.len(), |p| unsafe {
                result::memcpy_dtoh_async::<u8>(
                    std::slice::from_raw_parts_mut(p, chunk.len()),
                    sptr + off,
                    stream,
                )
                .unwrap_or_else(|e| panic!("TGERR: cuMemcpyDtoHAsync_v2: {e}"));
            });
            self.inner.synchronize();
            with_pinned(chunk.len(), |p| unsafe {
                std::ptr::copy_nonoverlapping(p, chunk.as_mut_ptr(), chunk.len());
            });
        }
        if crate::engine::prof::enabled() {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[copyout] {} MiB {dt:.3}s ({:.2} GB/s)",
                dest.len() >> 20,
                dest.len() as f64 / dt / 1e9
            );
        }
    }
    fn _copy_into(&self, dest: &dyn OpaqueT, src: &dyn OpaqueT) {
        assert_eq!(dest.size(), src.size(), "TGERR: copy size mismatch");
        self.inner.ctx.bind_to_thread().ok();
        // No `cuStreamSynchronize`: the copy is enqueued on the same stream as
        // the surrounding kernels, so program order already serializes it
        // (tinygrad's `CUDAAllocator._copy` likewise just posts the async D2D).
        // Syncing here cost ~1.2 ms per copy, and a DA3 forward emits ~290 of
        // them, i.e. the entire steady-state frame time.
        unsafe {
            result::memcpy_dtod_async(
                cuda_of(dest).ptr(),
                cuda_of(src).ptr(),
                src.size(),
                self.inner.stream.cu_stream(),
            )
        }
        .unwrap_or_else(|e| panic!("TGERR: cuMemcpyDtoDAsync_v2: {e}"));
    }
    fn _offset(&self, buf: &dyn OpaqueT, size: usize, offset: usize) -> Rc<dyn OpaqueT> {
        // `CUDAAllocator._offset`: CUdeviceptr_v2(buf.value + offset)
        let o = cuda_of(buf);
        assert!(offset + size <= o.size, "TGERR: offset out of range");
        Rc::new(CudaOpaque {
            slice: o.slice.clone(),
            base: o.base,
            offset: o.offset + offset,
            size,
        })
    }
    fn memory_info(&self) -> Option<MemoryInfo> {
        self.inner.ctx.bind_to_thread().ok()?;
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: `cuMemGetInfo_v2` writes two usize through valid pointers.
        let rc = unsafe { cudarc::driver::sys::cuMemGetInfo_v2(&mut free, &mut total) };
        (rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS).then_some(MemoryInfo {
            total,
            free: Some(free),
        })
    }
}

// ---------------- compiler ----------------

/// NVRTC include search paths for `cuda_bf16.h`/`cuda_fp16.h`/`cuda_fp8.h`.
fn nvrtc_include_dirs() -> Vec<String> {
    match crate::helpers::env::get("CUDA_PATH") {
        Some(p) if !p.is_empty() => vec![format!("{p}/include")],
        _ => vec![
            "/usr/local/cuda/include".to_string(),
            "/usr/include".to_string(),
            "/opt/cuda/include".to_string(),
        ],
    }
}

/// Compile one CUDA C source with NVRTC (`thread`-safe: no shared state).
///
/// The loader is version-agnostic ([`crate::runtime::nvrtc`]), so the toolkit
/// installed at run time does not have to match the one used to build.
fn nvrtc_compile(src: &str, arch: &str) -> Vec<u8> {
    crate::runtime::nvrtc::compile(src, arch, &nvrtc_include_dirs()).unwrap_or_else(|e| {
        panic!("TGERR: NVRTC Compile Error ({arch})\n--- src ---\n{src}\n--- e ---\n{e}")
    })
}

fn ptx_cache_key(arch: &str, src: &str) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    src.hash(&mut h);
    format!("{arch}:{:016x}:{}", h.finish(), src.len())
}

struct CudaCompiler {
    inner: Rc<CudaInner>,
}

impl Comp for CudaCompiler {
    /// `NVRTCCompiler.compile` — CUDA C source → PTX bytes.
    fn compile(&self, src: &str) -> Vec<u8> {
        // python: `--gpu-architecture={arch}` plus the CUDA include search
        // paths for cuda_bf16.h/cuda_fp16.h/cuda_fp8.h.
        nvrtc_compile(src, &self.inner.arch)
    }

    fn compile_cached(&self, src: &str) -> Vec<u8> {
        if let Some(v) = self.inner.compile_cache.borrow().get(src) {
            return v;
        }
        // NVRTC is slow; cache the PTX on disk like tinygrad's CCACHE so a
        // second process doesn't recompile all ~100 MNIST kernels (minutes).
        let mut h = std::collections::hash_map::DefaultHasher::new();
        src.hash(&mut h);
        let key = format!("{}:{:016x}:{}", self.inner.arch, h.finish(), src.len());
        if let Some(s) = crate::engine::disk_cache::get("cuda_ptx", &key) {
            let lib = s.into_bytes();
            self.inner.compile_cache.borrow_mut().put(src, lib.clone());
            return lib;
        }
        let lib = self.compile(src);
        if let Ok(text) = std::str::from_utf8(&lib) {
            crate::engine::disk_cache::put("cuda_ptx", &key, text);
        }
        self.inner.compile_cache.borrow_mut().put(src, lib.clone());
        lib
    }

    /// Parallel NVRTC over a batch of kernel sources. NVRTC programs are
    /// independent, so the compiles are spread over threads; cache/disk lookups
    /// stay serial.
    fn compile_batch(&self, srcs: &[String]) -> Vec<Vec<u8>> {
        if srcs.len() <= 1 {
            return srcs.iter().map(|s| self.compile_cached(s)).collect();
        }
        let mut out: Vec<Option<Vec<u8>>> = vec![None; srcs.len()];
        // Identical sources repeat across transformer blocks/optimizer params;
        // compile each unique source once and fan the result out.
        let mut unique: Vec<(String, Vec<usize>, String)> = Vec::new();
        for (i, src) in srcs.iter().enumerate() {
            if let Some(v) = self.inner.compile_cache.borrow().get(src) {
                out[i] = Some(v);
                continue;
            }
            let key = ptx_cache_key(&self.inner.arch, src);
            if let Some(text) = crate::engine::disk_cache::get("cuda_ptx", &key) {
                let lib = text.into_bytes();
                self.inner.compile_cache.borrow_mut().put(src, lib.clone());
                out[i] = Some(lib);
                continue;
            }
            if let Some(g) = unique.iter_mut().find(|(s, _, _)| s == src) {
                g.1.push(i);
            } else {
                unique.push((src.clone(), vec![i], key));
            }
        }
        if !unique.is_empty() {
            let t0 = std::time::Instant::now();
            let arch = self.inner.arch.clone();
            // NVRTC gains flatten after a handful of workers; cap the default
            // so a many-core box does not spawn 24 short-lived threads per batch.
            let cap = crate::helpers::env::get("AUTORUST_COMPILE_THREADS")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8);
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(cap)
                .min(unique.len())
                .max(1);
            let next = AtomicUsize::new(0);
            let compiled = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for _ in 0..threads {
                    handles.push(scope.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let j = next.fetch_add(1, Ordering::Relaxed);
                            if j >= unique.len() {
                                break;
                            }
                            local.push((j, nvrtc_compile(&unique[j].0, &arch)));
                        }
                        local
                    }));
                }
                let mut all = Vec::new();
                for h in handles {
                    all.extend(h.join().unwrap());
                }
                all
            });
            if crate::helpers::env::get("AUTORUST_COMPILE_DEBUG").is_some() {
                eprintln!(
                    "CB srcs={} unique={} threads={} ms={:.1}",
                    srcs.len(),
                    unique.len(),
                    threads,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            for (j, lib) in compiled {
                let (src, idxs, key) = &unique[j];
                if let Ok(text) = std::str::from_utf8(&lib) {
                    crate::engine::disk_cache::put("cuda_ptx", key, text);
                }
                self.inner.compile_cache.borrow_mut().put(src, lib.clone());
                for &i in idxs {
                    out[i] = Some(lib.clone());
                }
            }
        }
        out.into_iter().map(|v| v.unwrap()).collect()
    }
}

// ---------------- program ----------------

/// `CUDAProgram` — load the PTX module, fetch the kernel, launch it.
pub struct CudaProgram {
    inner: Rc<CudaInner>,
    /// `module` is kept alive for `func` (python `self.module`/`self.prg`).
    #[allow(dead_code)]
    module: Arc<CudaModule>,
    func: CudaFunction,
    name: String,
    signature: Vec<(i64, DTypeId)>,
    /// Content hash of the compiled artifact (same key the runtime cache uses).
    /// Printed by KPROF so two kernels that share a name can be told apart.
    key: u64,
}

/// `AUTORUST_KPROF=1` synchronizes after each kernel and prints its name/time.
/// This serializes launches (so it is a profiling aid, not a benchmark mode),
/// but it works without GPU performance-counter permissions.
fn kprof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::helpers::env::get("AUTORUST_KPROF").is_some())
}

impl CudaProgram {
    fn new(inner: Rc<CudaInner>, obj: &TinyElf) -> CudaProgram {
        // `obj.lib` holds the PTX text produced by `CudaCompiler.compile`.
        let ptx_src = String::from_utf8(obj.lib.clone()).expect("TGERR: CUDA elf lib not utf8");
        let load_t = crate::engine::prof::enabled().then(std::time::Instant::now);
        let module = inner
            .ctx
            .load_module(Ptx::from_src(ptx_src))
            .unwrap_or_else(|e| panic!("TGERR: cuModuleLoadData: {e}"));
        let func = module
            .load_function(&obj.name)
            .unwrap_or_else(|e| panic!("TGERR: cuModuleGetFunction({}): {e}", obj.name));
        if let Some(t) = load_t {
            crate::engine::prof::add("cuda.module_load", t.elapsed().as_secs_f64());
        }
        if crate::helpers::env::get_os("AUTORUST_KERNEL_INFO").is_some() {
            use cudarc::driver::sys;
            let f = func.cu_function();
            let get = |a: sys::CUfunction_attribute| -> i32 {
                let mut v: std::ffi::c_int = 0;
                unsafe { sys::cuFuncGetAttribute(&mut v, a, f) };
                v
            };
            eprintln!(
                "[cuda] {}: {} regs, {} max threads, {} B shared, {} B local",
                obj.name,
                get(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS),
                get(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
                get(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
                get(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            );
        }
        CudaProgram {
            inner,
            module,
            func,
            name: obj.name.clone(),
            signature: obj.signature.clone(),
            key: crate::runtime::device::elf_key(obj),
        }
    }
}

impl Prog for CudaProgram {
    fn call(
        &mut self,
        bufs: &[Rc<dyn OpaqueT>],
        global_size: [usize; 3],
        local_size: Option<[usize; 3]>,
        vals: &[i64],
        wait: bool,
    ) -> Option<f64> {
        self.inner.ctx.bind_to_thread().ok();
        // python `encode_args`: buffers are CUdeviceptr (u64) values, vars are
        // c_int<bitsize>. Keep every value alive until `launch` (the builder
        // stores raw pointers).
        let mut buf_ptrs: Vec<u64> = Vec::new();
        let mut v8: Vec<i8> = Vec::new();
        let mut v16: Vec<i16> = Vec::new();
        let mut v32: Vec<i32> = Vec::new();
        let mut v64: Vec<i64> = Vec::new();
        for (slot, dt) in self.signature.iter() {
            if (*slot as usize) < bufs.len() {
                buf_ptrs.push(cuda_of(&*bufs[*slot as usize]).ptr());
            } else {
                let v = vals[(*slot as usize) - bufs.len()];
                match dt.bitsize() {
                    8 => v8.push(v as i8),
                    16 => v16.push(v as i16),
                    32 => v32.push(v as i32),
                    64 => v64.push(v),
                    b => panic!("TGERR: CUDA val arg bitsize {b}"),
                }
            }
        }
        let mut args = self.inner.stream.launch_builder(&self.func);
        let (mut bi, mut i8i, mut i16i, mut i32i, mut i64i) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for (slot, dt) in self.signature.iter() {
            if (*slot as usize) < bufs.len() {
                args.arg(&buf_ptrs[bi]);
                bi += 1;
            } else {
                match dt.bitsize() {
                    8 => {
                        args.arg(&v8[i8i]);
                        i8i += 1;
                    }
                    16 => {
                        args.arg(&v16[i16i]);
                        i16i += 1;
                    }
                    32 => {
                        args.arg(&v32[i32i]);
                        i32i += 1;
                    }
                    64 => {
                        args.arg(&v64[i64i]);
                        i64i += 1;
                    }
                    b => panic!("TGERR: CUDA val arg bitsize {b}"),
                }
            }
        }
        // python passes global_size as gridDim and local_size as blockDim.
        let ls = local_size.unwrap_or([1, 1, 1]);
        let cfg = LaunchConfig {
            grid_dim: (
                global_size[0] as u32,
                global_size[1] as u32,
                global_size[2] as u32,
            ),
            block_dim: (ls[0] as u32, ls[1] as u32, ls[2] as u32),
            shared_mem_bytes: 0,
        };
        let start = std::time::Instant::now();
        unsafe { args.launch(cfg) }.unwrap_or_else(|e| panic!("TGERR: cuLaunchKernel: {e}"));
        if kprof_enabled() && !wait {
            self.inner.synchronize();
            let secs = start.elapsed().as_secs_f64();
            // Key by program content: kernel names encode the loop structure and
            // collide between distinct programs, so a name alone misattributes
            // aggregate time.
            eprintln!("KPROF\t{}\t{secs:.6}\t{:016x}", self.name, self.key);
            return Some(secs);
        }
        if wait {
            self.inner.synchronize();
            return Some(start.elapsed().as_secs_f64());
        }
        None
    }
}

// ---------------- renderer ----------------

/// `CUDARenderer` — cstyle with the CUDA flavor.
pub struct CudaUopRenderer {
    facts: Renderer,
}

impl UopRenderer for CudaUopRenderer {
    fn facts(&self) -> &Renderer {
        &self.facts
    }
    fn render(&self, ctx: &mut UOpCtx, lst: &[UopId]) -> String {
        crate::renderer::cstyle::render_cuda(ctx, lst)
    }
}

// ---------------- device + registration ----------------

/// Trivial kernel used to prove NVRTC can target this GPU and the driver can
/// load the resulting PTX, before the backend is offered to the scheduler.
const PROBE_SRC: &str =
    "extern \"C\" __global__ void autorust_probe(float *out) { out[threadIdx.x] = 1.0f; }";

/// Compile + load a one-line kernel for this device's SM, pinning the newest
/// installed NVRTC whose PTX the driver accepts. Catches every version mismatch
/// that used to abort mid-run: no NVRTC, an NVRTC too old for the GPU
/// (`sm_120` on CUDA 12.4), or PTX a toolkit newer than the driver cannot load.
fn validate_nvrtc(ctx: &std::sync::Arc<CudaContext>, arch: &str) -> Result<(), String> {
    crate::runtime::nvrtc::compile_validated(PROBE_SRC, arch, &nvrtc_include_dirs(), |ptx| {
        let text = String::from_utf8_lossy(ptx).into_owned();
        ctx.load_module(Ptx::from_src(text))
            .map(|_| ())
            .map_err(|e| e.to_string())
    })
    .map(|_| ())
}

fn probe_device(ordinal: usize) -> Result<(), String> {
    if unsafe { !cudarc::driver::sys::is_culib_present() } {
        return Err("CUDA driver library not found".to_string());
    }
    // `CudaContext::new` panics via cudarc's `culib()` only when the driver
    // library is missing; the check above makes that path unreachable.
    let ctx = CudaContext::new(ordinal).map_err(|e| format!("cuInit/cuCtxCreate: {e}"))?;
    let (major, minor) = ctx
        .compute_capability()
        .map_err(|e| format!("compute capability: {e}"))?;
    let arch = format!("sm_{major}{minor}");
    validate_nvrtc(&ctx, &arch)?;
    // Same context is still current: probe the other runtime library (cuBLAS)
    // while we are here, so `host_gemm` scheduling sees the real answer.
    crate::runtime::cublas::probe_current_context();
    Ok(())
}

/// Whether CUDA device `ordinal` can actually compile and load a kernel.
///
/// This is the `available()` gate used by device selection: the CUDA driver
/// and NVRTC are separate installs and may come from different toolkit
/// versions, so checking only `libcuda` (the old behavior) could select CUDA
/// and then panic at the first compile. Probing the real compiler path lets
/// `default_device()` fall through to CL/RUST/CPU when the toolkit is missing,
/// mismatched, or too old for the GPU.
///
/// The result is cached per ordinal because the probe opens a context and
/// compiles a kernel (~tens of ms once). A one-time warning explains the
/// fallback.
pub fn device_available(ordinal: usize) -> bool {
    static PROBES: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
    let probes = PROBES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(ok) = probes
        .lock()
        .map(|p| p.get(&ordinal).copied())
        .unwrap_or(None)
    {
        return ok;
    }
    let result = probe_device(ordinal);
    let ok = result.is_ok();
    if let Err(reason) = &result {
        static WARNED: OnceLock<()> = OnceLock::new();
        // Only explain the fallback when a driver exists: otherwise CUDA is
        // simply absent and the usual priority pick is silent.
        if unsafe { cudarc::driver::sys::is_culib_present() } {
            WARNED.get_or_init(|| {
                eprintln!(
                    "autorust: CUDA device {ordinal} disabled, falling back to the next backend: {reason}"
                );
            });
        }
    }
    if let Ok(mut cache) = probes.lock() {
        cache.insert(ordinal, ok);
    }
    ok
}

/// Whether CUDA device 0 is usable (the default-device probe).
pub fn available() -> bool {
    device_available(0)
}

/// Number of CUDA devices the driver reports (`0` without a driver).
pub fn device_count() -> usize {
    if unsafe { !cudarc::driver::sys::is_culib_present() } {
        return 0;
    }
    CudaContext::device_count().unwrap_or(0).max(0) as usize
}

/// A factory for the device named `name` (`CUDA` or `CUDA:N`).
fn factory(name: String) -> crate::runtime::device::DeviceFactory {
    Rc::new(move || {
        let inner = Rc::new(CudaInner::open(&name));
        let facts = Renderer::cuda(&inner.arch);
        let renderer: Box<dyn UopRenderer> = Box::new(CudaUopRenderer { facts });
        // `CUDARenderer.compiler` = NVRTCCompiler; the elf lib is the PTX text.
        let compiler: Rc<dyn Comp> = Rc::new(CudaCompiler {
            inner: inner.clone(),
        });
        let allocator = LruAllocator::with_backend(Box::new(CudaAllocator {
            inner: inner.clone(),
        }));
        let ctor: crate::runtime::device::RuntimeCtor = {
            let inner = inner.clone();
            Rc::new(move |elf| Rc::new(RefCell::new(CudaProgram::new(inner.clone(), elf))))
        };
        let dev = Compiled::new(&name, renderer, allocator, compiler, ctor);
        // Install the dispatcher whenever the library loads: whether a host
        // GEMM is *emitted* is the scheduler's decision (`AUTORUST_CUBLAS`),
        // and an already-open device must still be able to run one.
        if crate::runtime::cublas::probe_current_context() {
            let inner2 = inner.clone();
            *dev.host_exec.borrow_mut() =
                Some(Box::new(move |bufs, desc| inner2.host_gemm(bufs, desc)));
        }
        dev
    })
}

/// The `CUDADevice` composition + `Device._DeviceMap["CUDA"]` assignment.
pub fn register() {
    register_device("CUDA", factory("CUDA".into()));
    // Multi-GPU: `CUDA:1`, `CUDA:2`, ... through the same composition.
    crate::runtime::device::register_device_family(
        "CUDA",
        Rc::new(|name| factory(name.to_string())),
    );
}
