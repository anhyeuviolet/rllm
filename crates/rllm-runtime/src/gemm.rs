//! BF16 (`cuBLASLt`) and FP8 block-128x128 (`NVRTC`) GEMM backends plus CPU emulated references.

use std::ffi::c_void;
use std::mem;
use std::sync::Arc;

use cudarc::cublaslt::{result as lt_result, sys as lt_sys};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg, sys as cu_sys,
};
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne, f32_to_fp8_e4m3_rne, fp8_e4m3_to_f32};
use rllm_cuda::ensure_toolkit_libraries;

use crate::kernels::runtime_ptx;
use crate::workspace::{self, Scratch};
use crate::{Result, RuntimeError};

const BLOCK_K: usize = 128;

/// Binds `ctx` through [`rllm_cuda::context::bind`] unless this thread bound it last and it is
/// still current. Something else may have bound another context since: `CudaContext::new` binds
/// the one it makes, and dropping a context binds it.
pub(crate) fn bind_context_once(ctx: &Arc<CudaContext>) -> Result<()> {
    thread_local! {
        static LAST_CTX: std::cell::RefCell<std::sync::Weak<CudaContext>> =
            const { std::cell::RefCell::new(std::sync::Weak::new()) };
    }
    let ptr = Arc::as_ptr(ctx);
    let already_bound = LAST_CTX.with_borrow(|w| w.as_ptr() == ptr && w.strong_count() > 0)
        && cudarc::driver::result::ctx::get_current()? == Some(ctx.cu_ctx());
    if !already_bound {
        rllm_cuda::context::bind(ctx)?;
        LAST_CTX.set(Arc::downgrade(ctx));
    }
    Ok(())
}

/// The reference data and its tolerances were recorded on the RTX 5070 Ti, which has 70 SMs.
/// `cuBLASLt` picks the algorithm, including how K is split and where partial sums are rounded
/// to BF16, from the SM count. On the 110 SMs of the RTX PRO 5000 its own choice moves several
/// blocks past their tolerance, so every card is asked for the choice of the reference card.
const REFERENCE_SM_COUNT: i32 = 70;
#[cfg(feature = "profile")]
static PINNED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

struct LtMatrixLayout(lt_sys::cublasLtMatrixLayout_t);

impl LtMatrixLayout {
    fn new(dtype: lt_sys::cudaDataType, rows: u64, cols: u64, ld: i64) -> Result<Self> {
        Ok(Self(lt_result::create_matrix_layout(
            dtype, rows, cols, ld,
        )?))
    }
}

impl Drop for LtMatrixLayout {
    fn drop(&mut self) {
        // SAFETY: descriptor was created by `create_matrix_layout` and not yet freed.
        let _ = unsafe { lt_result::destroy_matrix_layout(self.0) };
    }
}

struct LtMatmulDesc(lt_sys::cublasLtMatmulDesc_t);

impl LtMatmulDesc {
    fn new(
        compute_type: lt_sys::cublasComputeType_t,
        scale_type: lt_sys::cudaDataType,
    ) -> Result<Self> {
        Ok(Self(lt_result::create_matmul_desc(
            compute_type,
            scale_type,
        )?))
    }

    fn set_sm_count_target(&self, count: i32) -> Result<()> {
        // SAFETY: the attribute is a 32-bit integer read during the call.
        unsafe {
            lt_result::set_matmul_desc_attribute(
                self.0,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                (&raw const count).cast::<c_void>(),
                mem::size_of::<i32>(),
            )?;
        }
        Ok(())
    }

    fn set_transpose(&self, transa: bool, transb: bool) -> Result<()> {
        let ta: i32 = i32::from(transa);
        let tb: i32 = i32::from(transb);
        // SAFETY: `ta`/`tb` point to valid 32-bit `cublasOperation_t` values.
        unsafe {
            lt_result::set_matmul_desc_attribute(
                self.0,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const ta).cast::<c_void>(),
                mem::size_of::<i32>(),
            )?;
            lt_result::set_matmul_desc_attribute(
                self.0,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                (&raw const tb).cast::<c_void>(),
                mem::size_of::<i32>(),
            )?;
        }
        Ok(())
    }
}

impl Drop for LtMatmulDesc {
    fn drop(&mut self) {
        // SAFETY: descriptor was created by `create_matmul_desc` and not yet freed.
        let _ = unsafe { lt_result::destroy_matmul_desc(self.0) };
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum Reduction {
    Fp32,
    LibraryDefault,
}

struct LtMatmulPref(lt_sys::cublasLtMatmulPreference_t);

impl LtMatmulPref {
    fn new(max_workspace: usize, reduction: Reduction) -> Result<Self> {
        let handle = lt_result::create_matmul_pref()?;
        let pref = Self(handle);
        // SAFETY: `max_workspace` is a `usize` matching `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`.
        unsafe {
            lt_result::set_matmul_pref_attribute(
                handle,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&raw const max_workspace).cast::<c_void>(),
                mem::size_of::<usize>(),
            )?;
            if matches!(reduction, Reduction::Fp32) {
                let reduction_mask = 2u32; // CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                lt_result::set_matmul_pref_attribute(
                    handle,
                    lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    (&raw const reduction_mask).cast::<c_void>(),
                    mem::size_of::<u32>(),
                )?;
            }
        }
        Ok(pref)
    }
}

impl Drop for LtMatmulPref {
    fn drop(&mut self) {
        // SAFETY: preference was created by `create_matmul_pref` and not yet freed.
        let _ = unsafe { lt_result::destroy_matmul_pref(self.0) };
    }
}

struct MatmulPlan {
    desc: LtMatmulDesc,
    a_layout: LtMatrixLayout,
    b_layout: LtMatrixLayout,
    c_layout: LtMatrixLayout,
    heuristic: lt_sys::cublasLtMatmulHeuristicResult_t,
}

impl MatmulPlan {
    fn new(
        handle: lt_sys::cublasLtHandle_t,
        workspace_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
        reduction: Reduction,
    ) -> Result<Self> {
        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T is column-major Y^T[N, M] = W[K, N]^T @ X[K, M].
        let bf16 = lt_sys::cudaDataType_t::CUDA_R_16BF;
        let a_layout = LtMatrixLayout::new(bf16, k as u64, n as u64, k as i64)?;
        let b_layout = LtMatrixLayout::new(bf16, k as u64, m as u64, k as i64)?;
        let c_layout = LtMatrixLayout::new(bf16, n as u64, m as u64, n as i64)?;

        let desc = LtMatmulDesc::new(
            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt_sys::cudaDataType_t::CUDA_R_32F,
        )?;
        desc.set_transpose(true, false)?;
        #[cfg(feature = "profile")]
        let pinned = *PINNED.get_or_init(|| std::env::var_os("RLLM_PROFILE_NATIVE_SM").is_none());
        #[cfg(not(feature = "profile"))]
        let pinned = true;
        if pinned {
            desc.set_sm_count_target(REFERENCE_SM_COUNT)?;
        }
        let pref = LtMatmulPref::new(workspace_bytes, reduction)?;

        // SAFETY: descriptors are live for the duration of heuristic selection.
        let heuristic = unsafe {
            lt_result::get_matmul_algo_heuristic(
                handle, desc.0, a_layout.0, b_layout.0, c_layout.0, c_layout.0, pref.0,
            )?
        };
        Ok(Self {
            desc,
            a_layout,
            b_layout,
            c_layout,
            heuristic,
        })
    }
}

/// Safe `cuBLASLt` BF16 row-major GEMM runner (`Y[M, N] = X[M, K] @ W[N, K]^T`) with F32 accumulation.
pub struct Bf16Gemm {
    plans: std::collections::HashMap<(usize, usize, usize, Reduction), MatmulPlan>,
    handle: lt_sys::cublasLtHandle_t,
    stream: Arc<CudaStream>,
    gemv_r1: CudaFunction,
    gemv_r2: CudaFunction,
    gemv_r4: CudaFunction,
    /// By tiles of two and four rows of `x`, then one, two and four rows of `w` per warp.
    gemv_rows: [[CudaFunction; 3]; 2],
    shared_m1_gate_up_logit: CudaFunction,
    workspace: CudaSlice<u8>,
    workspace_bytes: usize,
    last_heuristic_workspace_bytes: usize,
}

impl Bf16Gemm {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self> {
        ensure_toolkit_libraries()?;
        let ctx = stream.context();
        rllm_cuda::context::bind(ctx)?;
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let module = ctx.load_module(runtime_ptx(info.compute_capability)?)?;
        let major = info.compute_capability.0;
        let workspace_bytes = if major >= 9 { 32 << 20 } else { 4 << 20 };
        // SAFETY: workspace is opaque scratch owned exclusively by this handle.
        let workspace = unsafe { stream.alloc::<u8>(workspace_bytes)? };
        let handle = lt_result::create_handle()?;
        Ok(Self {
            handle,
            gemv_r1: module.load_function("bf16_gemv_m1_r1")?,
            gemv_r2: module.load_function("bf16_gemv_m1_r2")?,
            gemv_r4: module.load_function("bf16_gemv_m1_r4")?,
            gemv_rows: [
                [
                    module.load_function("bf16_gemv_rows2_r1")?,
                    module.load_function("bf16_gemv_rows2_r2")?,
                    module.load_function("bf16_gemv_rows2_r4")?,
                ],
                [
                    module.load_function("bf16_gemv_rows4_r1")?,
                    module.load_function("bf16_gemv_rows4_r2")?,
                    module.load_function("bf16_gemv_rows4_r4")?,
                ],
            ],
            shared_m1_gate_up_logit: module.load_function("bf16_m1_shared_gate_up_swiglu_logit")?,
            stream,
            workspace,
            workspace_bytes,
            last_heuristic_workspace_bytes: 0,
            plans: Default::default(),
        })
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    pub fn last_heuristic_workspace_bytes(&self) -> usize {
        self.last_heuristic_workspace_bytes
    }

    /// Computes row-major `y[m, n] = x[m, k] @ w[n, k]^T` with `BF16` storage and `F32` accumulate.
    pub fn matmul_nt(
        &mut self,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.matmul_with_reduction(x, w, y, m, n, k, Reduction::Fp32)
    }

    /// 110-SM warp-reduced BF16 M=1 GEMV for aligned `K` (`256..=8192`), falling back to `cuBLASLt` otherwise.
    pub(crate) fn matmul_m1_fast(
        &mut self,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        if x.len() < k || w.len() < n * k || y.len() < n {
            return Err(RuntimeError::Invalid(format!(
                "BF16 GEMV slice length mismatch for N={n}, K={k}"
            )));
        }
        if !(256..=8192).contains(&k) || !k.is_multiple_of(256) {
            return self.matmul_nt(x, w, y, 1, n, k);
        }
        bind_context_once(self.stream.context())?;
        let (n_u32, k_u32) = (n as u32, k as u32);
        let shared_mem_bytes = (k * 2) as u32;
        let (func, cfg) = if n > 8192 {
            (
                &self.gemv_r4,
                LaunchConfig {
                    grid_dim: (n_u32.div_ceil(32), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes,
                },
            )
        } else if n > 2048 {
            (
                &self.gemv_r2,
                LaunchConfig {
                    grid_dim: (n_u32.div_ceil(8), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes,
                },
            )
        } else {
            (
                &self.gemv_r1,
                LaunchConfig {
                    grid_dim: (n_u32.div_ceil(4), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes,
                },
            )
        };
        let mut launch = self.stream.launch_builder(func);
        launch.arg(x).arg(w).arg(y).arg(&n_u32).arg(&k_u32);
        // SAFETY: `x[K]`, `w[N, K]`, `y[N]` match checked lengths and `shared_mem_bytes = K * 2`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// `matmul_m1_fast` for each of `m` rows, bit for bit, reading `w` once per two or four rows.
    pub(crate) fn matmul_rows(
        &mut self,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0
            || n == 0
            || x.len() < m * k
            || w.len() < n * k
            || y.len() < m * n
            || !(256..=8192).contains(&k)
            || !k.is_multiple_of(256)
        {
            return Err(RuntimeError::Invalid(format!(
                "BF16 GEMV shape mismatch for M={m}, N={n}, K={k}"
            )));
        }
        if m == 1 {
            return self.matmul_m1_fast(x, w, y, n, k);
        }
        bind_context_once(self.stream.context())?;
        // The rows of a tile have to fit the 48 KiB of shared memory that a block may use.
        let tile = if m == 2 || k > 6144 { 2 } else { 4 };
        // As in `matmul_m1_fast`.
        let (size, outputs, threads) = match n {
            ..=2048 => (0, 4, 128),
            2049..=8192 => (1, 8, 128),
            _ => (2, 32, 256),
        };
        let (m_u32, n_u32, k_u32) = (m as u32, n as u32, k as u32);
        let func = &self.gemv_rows[usize::from(tile == 4)][size];
        let mut launch = self.stream.launch_builder(func);
        launch
            .arg(x)
            .arg(w)
            .arg(y)
            .arg(&n_u32)
            .arg(&k_u32)
            .arg(&m_u32);
        // SAFETY: `x[M, K]`, `w[N, K]` and `y[M, N]` were checked. A block stages `tile` rows.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (m_u32.div_ceil(tile), n_u32.div_ceil(outputs), 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: tile * k_u32 * 2,
            })?
        };
        Ok(())
    }

    /// Fused shared-expert `gate_proj`, `up_proj`, SwiGLU, and `shared_logit` in one launch, with
    /// the arithmetic of a single row for each of `rows`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shared_gate_up_swiglu_logit_rows(
        &self,
        x: &CudaSlice<u16>,
        w_gate: &CudaSlice<u16>,
        w_up: &CudaSlice<u16>,
        w_logit: &CudaSlice<u16>,
        mid_out: &mut CudaSlice<u16>,
        logit_out: &mut CudaSlice<u16>,
        rows: usize,
        inter_dim: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        if rows == 0
            || inter_dim == 0
            || hidden_dim == 0
            || !hidden_dim.is_multiple_of(256)
            || hidden_dim > 8192
        {
            return Err(RuntimeError::Invalid(format!(
                "invalid M=1 fused shared MoE dimensions I={inter_dim}, H={hidden_dim}"
            )));
        }
        if x.len() < rows * hidden_dim
            || w_gate.len() < inter_dim * hidden_dim
            || w_up.len() < inter_dim * hidden_dim
            || w_logit.len() < hidden_dim
            || mid_out.len() < rows * inter_dim
            || logit_out.len() < rows
        {
            return Err(RuntimeError::Invalid(
                "M=1 fused shared MoE buffer length mismatch".into(),
            ));
        }
        bind_context_once(self.stream.context())?;
        let (i_u32, h_u32) = (inter_dim as u32, hidden_dim as u32);
        let cfg = LaunchConfig {
            grid_dim: (i_u32.div_ceil(4) + 1, rows as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: h_u32 * 2,
        };
        let mut launch = self.stream.launch_builder(&self.shared_m1_gate_up_logit);
        launch
            .arg(x)
            .arg(w_gate)
            .arg(w_up)
            .arg(w_logit)
            .arg(mid_out)
            .arg(logit_out)
            .arg(&i_u32)
            .arg(&h_u32);
        // SAFETY: validated buffer sizes cover `x[H]`, `w_gate/w_up[I,H]`, `w_logit[H]`, `mid_out[I]`, `logit_out[1]`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_with_reduction(
        &mut self,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        m: usize,
        n: usize,
        k: usize,
        reduction: Reduction,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if x.len() < m * k || w.len() < n * k || y.len() < m * n {
            return Err(RuntimeError::Invalid(format!(
                "BF16 GEMM slice length mismatch for M={m}, N={n}, K={k}"
            )));
        }
        bind_context_once(self.stream.context())?;

        // Descriptors depend on shape and reduction, never on input pointers.
        // Bound retention even when callers submit arbitrary partial chunks.
        let key = (m, n, k, reduction);
        if self.plans.len() >= 128 && !self.plans.contains_key(&key) {
            self.plans.clear();
        }
        let plan = match self.plans.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(MatmulPlan::new(
                self.handle,
                self.workspace_bytes,
                m,
                n,
                k,
                reduction,
            )?),
        };
        let MatmulPlan {
            desc,
            a_layout,
            b_layout,
            c_layout,
            heuristic,
        } = &*plan;
        self.last_heuristic_workspace_bytes = heuristic.workspaceSize;

        let alpha = 1.0f32;
        let beta = 0.0f32;
        let (a_ptr, _ga) = w.device_ptr(&self.stream);
        let (b_ptr, _gb) = x.device_ptr(&self.stream);
        let (c_ptr, _gc) = y.device_ptr_mut(&self.stream);
        let (ws_ptr, _gw) = self.workspace.device_ptr(&self.stream);

        // SAFETY: `a`, `b`, `c`, and `workspace` remain pinned to `_ga/_gb/_gc/_gw` on `self.stream`.
        unsafe {
            lt_result::matmul(
                self.handle,
                desc.0,
                (&raw const alpha).cast::<c_void>(),
                (&raw const beta).cast::<c_void>(),
                a_ptr as *const c_void,
                a_layout.0,
                b_ptr as *const c_void,
                b_layout.0,
                c_ptr as *const c_void,
                c_layout.0,
                c_ptr as *mut c_void,
                c_layout.0,
                &raw const heuristic.algo,
                ws_ptr as *mut c_void,
                self.workspace_bytes,
                self.stream.cu_stream().cast(),
            )?;
        }
        Ok(())
    }
}

impl Drop for Bf16Gemm {
    fn drop(&mut self) {
        self.plans.clear();
        if !self.handle.is_null() {
            // SAFETY: handle was created by `create_handle` and is destroyed once.
            let _ = unsafe { lt_result::destroy_handle(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// NVRTC FP8 block-128x128 GEMM + dynamic activation quantization + SwiGLU MoE kernels.
pub struct Fp8BlockGemm {
    stream: Arc<CudaStream>,
    has_fp8_mma: bool,
    persistent_ctas: u32,
    quantize_act: CudaFunction,
    gemm_single: CudaFunction,
    gemm_batched: CudaFunction,
    routed_gate_up_swiglu: CudaFunction,
    m1_gate_up_swiglu: CudaFunction,
    m1_down: CudaFunction,
    moe_group_slots: CudaFunction,
    grouped_gate_up_swiglu_mma: CudaFunction,
    grouped_down_mma: CudaFunction,
    gemm_noact: CudaFunction,
    swiglu: CudaFunction,
    weighted_sum: CudaFunction,
    moe_weighted_sum_merge: CudaFunction,
    sigmoid_gate_mul: CudaFunction,
    merge_routed_shared: CudaFunction,
}

impl Fp8BlockGemm {
    pub fn new(ctx: &Arc<CudaContext>, stream: Arc<CudaStream>) -> Result<Self> {
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let has_fp8_mma = info.compute_capability >= (8, 9);
        let persistent_ctas = (info.sm_count.max(1) as u32) * 2;
        let ptx = runtime_ptx(info.compute_capability)?;
        let module = ctx.load_module(ptx)?;
        let grouped_gate_up_swiglu_mma =
            module.load_function("fp8_grouped_gate_up_swiglu_quant_mma")?;
        let grouped_down_mma = module.load_function("fp8_grouped_down_mma_bf16")?;
        if has_fp8_mma {
            grouped_gate_up_swiglu_mma.set_attribute(
                cu_sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                16384,
            )?;
            grouped_down_mma.set_attribute(
                cu_sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                16384,
            )?;
        }
        Ok(Self {
            stream,
            has_fp8_mma,
            persistent_ctas,
            quantize_act: module.load_function("quantize_act_fp8_block128")?,
            gemm_single: module.load_function("fp8_block128_gemm_bf16")?,
            gemm_batched: module.load_function("fp8_block128_batched_expert_gemm_bf16")?,
            routed_gate_up_swiglu: module.load_function("fp8_routed_gate_up_swiglu_bf16")?,
            m1_gate_up_swiglu: module.load_function("fp8_m1_gate_up_swiglu_bf16")?,
            m1_down: module.load_function("fp8_m1_down_bf16")?,
            moe_group_slots: module.load_function("moe_group_slots_256")?,
            grouped_gate_up_swiglu_mma,
            grouped_down_mma,
            gemm_noact: module.load_function("fp8_block128_noact_gemm_bf16")?,
            swiglu: module.load_function("swiglu_bf16")?,
            weighted_sum: module.load_function("expert_weighted_sum_bf16")?,
            moe_weighted_sum_merge: module.load_function("moe_weighted_sum_merge_bf16")?,
            sigmoid_gate_mul: module.load_function("sigmoid_gate_mul_bf16")?,
            merge_routed_shared: module.load_function("merge_routed_shared_bf16")?,
        })
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Quantizes `x_bf16[m, k]` dynamically per row and per 128-column block into `x_fp8` and `act_scales`.
    pub fn quantize_activations(
        &self,
        x_bf16: &CudaSlice<u16>,
        x_fp8: &mut CudaSlice<u8>,
        act_scales: &mut CudaSlice<f32>,
        m: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(BLOCK_K) {
            return Err(RuntimeError::Invalid(format!(
                "FP8 activation K={k} must be a multiple of {BLOCK_K}"
            )));
        }
        let num_kb = k / BLOCK_K;
        if x_bf16.len() < m * k || x_fp8.len() < m * k || act_scales.len() < m * num_kb {
            return Err(RuntimeError::Invalid(
                "quantize_activations buffer length mismatch".into(),
            ));
        }
        bind_context_once(self.stream.context())?;
        let total_blocks = u32::try_from(m * num_kb)
            .map_err(|_| RuntimeError::Invalid("quantize_activations block overflow".into()))?;
        let cfg = LaunchConfig {
            grid_dim: (total_blocks.div_ceil(8), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.quantize_act);
        launch
            .arg(x_bf16)
            .arg(x_fp8)
            .arg(act_scales)
            .arg(&total_blocks);
        // SAFETY: grid/block covers `total_blocks = m * num_kb` 128-elem blocks within buffer bounds.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Single-expert/linear FP8 block-128x128 GEMM with dynamic activation quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bf16(
        &self,
        x_bf16: &CudaSlice<u16>,
        w_fp8: &CudaSlice<u8>,
        w_scale_inv: &CudaSlice<f32>,
        y_bf16: &mut CudaSlice<u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(BLOCK_K) || !n.is_multiple_of(BLOCK_K) {
            return Err(RuntimeError::Invalid(format!(
                "FP8 block-128 GEMM requires N={n}, K={k} multiples of {BLOCK_K}"
            )));
        }
        let mut x_fp8 = workspace::uninit::<u8>(&self.stream, m * k)?;
        let mut act_scales = workspace::uninit::<f32>(&self.stream, m * (k / BLOCK_K))?;
        self.quantize_activations(x_bf16, x_fp8.write(), act_scales.write(), m, k)?;

        let cfg = LaunchConfig {
            grid_dim: (m as u32, n.div_ceil(32) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((k / BLOCK_K) * 4 + k) as u32,
        };
        let (n_u32, k_u32) = (n as u32, k as u32);
        let mut launch = self.stream.launch_builder(&self.gemm_single);
        launch
            .arg(&x_fp8)
            .arg(&act_scales)
            .arg(w_fp8)
            .arg(w_scale_inv)
            .arg(y_bf16)
            .arg(&n_u32)
            .arg(&k_u32);
        // SAFETY: `x_fp8[m,k]`, `act_scales[m,k/128]`, `w_fp8[n,k]`, `w_scale_inv[n/128,k/128]`, `y_bf16[m,n]`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Control path WITHOUT activation quantization (`noact`), proving the `0.0024` tolerance gate rejects it.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_noact_bf16(
        &self,
        x_bf16: &CudaSlice<u16>,
        w_fp8: &CudaSlice<u8>,
        w_scale_inv: &CudaSlice<f32>,
        y_bf16: &mut CudaSlice<u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(BLOCK_K) || !n.is_multiple_of(BLOCK_K) {
            return Err(RuntimeError::Invalid(format!(
                "FP8 block-128 noact GEMM requires N={n}, K={k} multiples of {BLOCK_K}"
            )));
        }
        bind_context_once(self.stream.context())?;
        let cfg = LaunchConfig {
            grid_dim: (m as u32, (n / 8) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n_u32, k_u32) = (n as u32, k as u32);
        let mut launch = self.stream.launch_builder(&self.gemm_noact);
        launch
            .arg(x_bf16)
            .arg(w_fp8)
            .arg(w_scale_inv)
            .arg(y_bf16)
            .arg(&n_u32)
            .arg(&k_u32);
        // SAFETY: dimensions match validated buffer shapes.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Pointer-table routed FP8 block-128x128 GEMM (`S` rows indexed by `expert_ids[s]`).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_expert_matmul_bf16(
        &self,
        x_fp8: &CudaSlice<u8>,
        act_scales: &CudaSlice<f32>,
        w_ptrs: &CudaSlice<u64>,
        ws_ptrs: &CudaSlice<u64>,
        expert_ids: &CudaSlice<i32>,
        y_bf16: &mut CudaSlice<u16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.expert_rows(
            x_fp8, act_scales, w_ptrs, ws_ptrs, expert_ids, y_bf16, rows, n, k, 1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn expert_rows(
        &self,
        x_fp8: &CudaSlice<u8>,
        act_scales: &CudaSlice<f32>,
        w_ptrs: &CudaSlice<u64>,
        ws_ptrs: &CudaSlice<u64>,
        expert_ids: &CudaSlice<i32>,
        y_bf16: &mut CudaSlice<u16>,
        rows: usize,
        n: usize,
        k: usize,
        repeat: usize,
    ) -> Result<()> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        if !k.is_multiple_of(BLOCK_K) || !n.is_multiple_of(BLOCK_K) {
            return Err(RuntimeError::Invalid(format!(
                "FP8 batched GEMM requires N={n}, K={k} multiples of {BLOCK_K}"
            )));
        }
        bind_context_once(self.stream.context())?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, n.div_ceil(32) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((k / BLOCK_K) * 4 + k) as u32,
        };
        let (n_u32, k_u32) = (n as u32, k as u32);
        if repeat == 0
            || !rows.is_multiple_of(repeat)
            || expert_ids.len() != rows
            || x_fp8.len() < rows / repeat * k
            || act_scales.len() < rows / repeat * (k / BLOCK_K)
            || y_bf16.len() < rows * n
        {
            return Err(RuntimeError::Invalid("invalid expert row layout".into()));
        }
        let repeats = u32::try_from(repeat)
            .map_err(|_| RuntimeError::Invalid("invalid repeat count".into()))?;
        let mut launch = self.stream.launch_builder(&self.gemm_batched);
        launch
            .arg(x_fp8)
            .arg(act_scales)
            .arg(w_ptrs)
            .arg(ws_ptrs)
            .arg(expert_ids)
            .arg(y_bf16)
            .arg(&n_u32)
            .arg(&k_u32)
            .arg(&repeats);
        // SAFETY: caller ensures `expert_ids` are in `0..w_ptrs.len()` and each pointer targets valid device memory.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Runs SwiGLU over separate `gate[rows, inner]` and `up[rows, inner]` BF16 tensors on `stream`.
    pub(crate) fn swiglu_separate_on(
        &self,
        stream: &CudaStream,
        gate_bf16: &CudaSlice<u16>,
        up_bf16: &CudaSlice<u16>,
        out_bf16: &mut CudaSlice<u16>,
        rows: usize,
        inner_dim: usize,
    ) -> Result<()> {
        if rows == 0 || inner_dim == 0 {
            return Ok(());
        }
        bind_context_once(stream.context())?;
        let gx = if inner_dim.is_multiple_of(8) {
            (inner_dim / 8).div_ceil(256)
        } else {
            inner_dim.div_ceil(256)
        };
        let cfg = LaunchConfig {
            grid_dim: (gx as u32, rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (r, i, stride) = (rows as u32, inner_dim as u32, inner_dim as u32);
        let mut launch = stream.launch_builder(&self.swiglu);
        launch
            .arg(gate_bf16)
            .arg(up_bf16)
            .arg(out_bf16)
            .arg(&r)
            .arg(&i)
            .arg(&stride)
            .arg(&stride);
        // SAFETY: gate, up, and out hold `rows * inner_dim` BF16 elements and caller synchronizes across streams.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Runs SwiGLU over separate `gate[rows, inner]` and `up[rows, inner]` BF16 tensors.
    pub fn swiglu_separate(
        &self,
        gate_bf16: &CudaSlice<u16>,
        up_bf16: &CudaSlice<u16>,
        out_bf16: &mut CudaSlice<u16>,
        rows: usize,
        inner_dim: usize,
    ) -> Result<()> {
        self.swiglu_separate_on(&self.stream, gate_bf16, up_bf16, out_bf16, rows, inner_dim)
    }

    /// Deterministic top-k weighted reduction (`down[T*top_k, H] * weights[T, top_k] -> out[T, H]`).
    pub fn expert_weighted_sum(
        &self,
        down_bf16: &CudaSlice<u16>,
        weights_bf16: &CudaSlice<u16>,
        out_bf16: &mut CudaSlice<u16>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        if num_tokens == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (hidden_dim.div_ceil(256) as u32, num_tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t, k, h) = (num_tokens as u32, top_k as u32, hidden_dim as u32);
        let mut launch = self.stream.launch_builder(&self.weighted_sum);
        launch
            .arg(down_bf16)
            .arg(weights_bf16)
            .arg(out_bf16)
            .arg(&t)
            .arg(&k)
            .arg(&h);
        // SAFETY: `down` holds `T*top_k*H`, `weights` holds `T*top_k`, `out` holds `T*H`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Fuses routed weighted reduction, shared-expert sigmoid gating, and routed+shared addition.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_weighted_sum_merge(
        &self,
        down_bf16: &CudaSlice<u16>,
        weights_bf16: &CudaSlice<u16>,
        shared_out: &CudaSlice<u16>,
        gate_logits: &CudaSlice<u16>,
        out_bf16: &mut CudaSlice<u16>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        if num_tokens == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let gx = if hidden_dim.is_multiple_of(8) {
            (hidden_dim / 8).div_ceil(256)
        } else {
            hidden_dim.div_ceil(256)
        };
        let cfg = LaunchConfig {
            grid_dim: (gx as u32, num_tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t, k, h) = (num_tokens as u32, top_k as u32, hidden_dim as u32);
        let mut launch = self.stream.launch_builder(&self.moe_weighted_sum_merge);
        launch
            .arg(down_bf16)
            .arg(weights_bf16)
            .arg(shared_out)
            .arg(gate_logits)
            .arg(out_bf16)
            .arg(&t)
            .arg(&k)
            .arg(&h);
        // SAFETY: shapes match `[T*top_k, H]`, `[T*top_k]`, `[T, H]`, `[T]`, `[T, H]`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Applies `bf16(sigmoid(gate_logits[t])) * shared_out[t, h]` in BF16.
    pub fn sigmoid_gate_mul(
        &self,
        shared_out: &CudaSlice<u16>,
        gate_logits: &CudaSlice<u16>,
        out_bf16: &mut CudaSlice<u16>,
        num_tokens: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        if num_tokens == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (hidden_dim.div_ceil(256) as u32, num_tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t, h) = (num_tokens as u32, hidden_dim as u32);
        let mut launch = self.stream.launch_builder(&self.sigmoid_gate_mul);
        launch
            .arg(shared_out)
            .arg(gate_logits)
            .arg(out_bf16)
            .arg(&t)
            .arg(&h);
        // SAFETY: shapes match `[T, H]` and `[T]`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Applies `bf16(bf16(routed[t, h]) + bf16(bf16(sigmoid(gate_logits[t])) * shared_out[t, h]))`.
    pub fn merge_routed_shared(
        &self,
        routed: &CudaSlice<u16>,
        shared_out: &CudaSlice<u16>,
        gate_logits: &CudaSlice<u16>,
        out_bf16: &mut CudaSlice<u16>,
        num_tokens: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        if num_tokens == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (hidden_dim.div_ceil(256) as u32, num_tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t, h) = (num_tokens as u32, hidden_dim as u32);
        let mut launch = self.stream.launch_builder(&self.merge_routed_shared);
        launch
            .arg(routed)
            .arg(shared_out)
            .arg(gate_logits)
            .arg(out_bf16)
            .arg(&t)
            .arg(&h);
        // SAFETY: shapes match `[T, H]` and `[T]`.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }

    /// Runs the full `FP8Experts` block using separate `gate_proj`, `up_proj`, `down_proj` pointer tables.
    #[allow(clippy::too_many_arguments)]
    pub fn run_routed_experts(
        &self,
        hidden_states_bf16: &CudaSlice<u16>,
        top_k_indices: &[i32],
        top_k_weights_bf16: &CudaSlice<u16>,
        gate_w_ptrs: &CudaSlice<u64>,
        gate_ws_ptrs: &CudaSlice<u64>,
        up_w_ptrs: &CudaSlice<u64>,
        up_ws_ptrs: &CudaSlice<u64>,
        down_w_ptrs: &CudaSlice<u64>,
        down_ws_ptrs: &CudaSlice<u64>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Result<Scratch<u16>> {
        let s = num_tokens
            .checked_mul(top_k)
            .ok_or_else(|| RuntimeError::Invalid("too many expert slots".into()))?;
        let experts = [
            gate_w_ptrs,
            gate_ws_ptrs,
            up_w_ptrs,
            up_ws_ptrs,
            down_w_ptrs,
            down_ws_ptrs,
        ]
        .iter()
        .map(|p| p.len())
        .min()
        .unwrap_or(0);
        if top_k_indices
            .iter()
            .any(|&id| id < 0 || id as usize >= experts)
            || top_k_weights_bf16.len() != s
            || num_tokens.checked_mul(hidden_dim) != Some(hidden_states_bf16.len())
        {
            return Err(RuntimeError::Invalid(
                "invalid routed expert ID or input length".into(),
            ));
        }
        if top_k_indices.len() != s {
            return Err(RuntimeError::Invalid(format!(
                "expected {s} top_k indices, got {}",
                top_k_indices.len()
            )));
        }
        let ids_dev = workspace::upload(&self.stream, top_k_indices)?;
        self.routed_device(
            hidden_states_bf16,
            &ids_dev,
            top_k_weights_bf16,
            gate_w_ptrs,
            gate_ws_ptrs,
            up_w_ptrs,
            up_ws_ptrs,
            down_w_ptrs,
            down_ws_ptrs,
            num_tokens,
            top_k,
            hidden_dim,
            intermediate_dim,
        )
    }

    fn can_use_grouped_mma(&self, num_tokens: usize, experts: usize) -> bool {
        self.has_fp8_mma && experts == 256 && num_tokens > 256
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn routed_down_outputs(
        &self,
        hidden_states_bf16: &CudaSlice<u16>,
        ids_dev: &CudaSlice<i32>,
        top_k_weights_bf16: &CudaSlice<u16>,
        gate_w_ptrs: &CudaSlice<u64>,
        gate_ws_ptrs: &CudaSlice<u64>,
        up_w_ptrs: &CudaSlice<u64>,
        up_ws_ptrs: &CudaSlice<u64>,
        down_w_ptrs: &CudaSlice<u64>,
        down_ws_ptrs: &CudaSlice<u64>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Result<Scratch<u16>> {
        if num_tokens.checked_mul(hidden_dim) != Some(hidden_states_bf16.len())
            || !hidden_dim.is_multiple_of(BLOCK_K)
        {
            return Err(RuntimeError::Invalid("invalid routed input shape".into()));
        }
        let mut x_fp8 = workspace::uninit::<u8>(&self.stream, num_tokens * hidden_dim)?;
        let mut act_scales =
            workspace::uninit::<f32>(&self.stream, num_tokens * (hidden_dim / BLOCK_K))?;
        self.quantize_activations(
            hidden_states_bf16,
            x_fp8.write(),
            act_scales.write(),
            num_tokens,
            hidden_dim,
        )?;
        self.routed_down_outputs_prequant(
            &x_fp8,
            &act_scales,
            ids_dev,
            top_k_weights_bf16,
            gate_w_ptrs,
            gate_ws_ptrs,
            up_w_ptrs,
            up_ws_ptrs,
            down_w_ptrs,
            down_ws_ptrs,
            num_tokens,
            top_k,
            hidden_dim,
            intermediate_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn routed_down_outputs_prequant(
        &self,
        x_fp8: &CudaSlice<u8>,
        act_scales: &CudaSlice<f32>,
        ids_dev: &CudaSlice<i32>,
        top_k_weights_bf16: &CudaSlice<u16>,
        gate_w_ptrs: &CudaSlice<u64>,
        gate_ws_ptrs: &CudaSlice<u64>,
        up_w_ptrs: &CudaSlice<u64>,
        up_ws_ptrs: &CudaSlice<u64>,
        down_w_ptrs: &CudaSlice<u64>,
        down_ws_ptrs: &CudaSlice<u64>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Result<Scratch<u16>> {
        let s = num_tokens
            .checked_mul(top_k)
            .ok_or_else(|| RuntimeError::Invalid("expert count overflow".into()))?;
        if !hidden_dim.is_multiple_of(BLOCK_K) || !intermediate_dim.is_multiple_of(BLOCK_K) {
            return Err(RuntimeError::Invalid(format!(
                "routed MoE requires H={hidden_dim}, I={intermediate_dim} multiples of {BLOCK_K}"
            )));
        }
        if top_k == 0
            || ids_dev.len() != s
            || top_k_weights_bf16.len() != s
            || x_fp8.len() != num_tokens * hidden_dim
            || act_scales.len() != num_tokens * (hidden_dim / BLOCK_K)
        {
            return Err(RuntimeError::Invalid("invalid routed input shape".into()));
        }
        let gate_experts = gate_w_ptrs.len().min(gate_ws_ptrs.len());
        let up_experts = up_w_ptrs.len().min(up_ws_ptrs.len());
        let down_experts = down_w_ptrs.len().min(down_ws_ptrs.len());
        let experts = gate_experts.min(up_experts).min(down_experts);
        bind_context_once(self.stream.context())?;
        let (h_u32, i_u32) = (hidden_dim as u32, intermediate_dim as u32);
        let mut down_out = workspace::uninit::<u16>(&self.stream, s * hidden_dim)?;

        if self.can_use_grouped_mma(num_tokens, experts) {
            let repeats = u32::try_from(top_k)
                .map_err(|_| RuntimeError::Invalid("invalid repeat count".into()))?;
            let max_tiles = s.div_ceil(64) + 256;
            let s_u32 = s as u32;
            let mut sorted_slots = workspace::uninit::<i32>(&self.stream, s)?;
            let mut tile_desc = workspace::uninit::<i32>(&self.stream, max_tiles * 4)?;
            let mut tile_meta = workspace::uninit::<i32>(&self.stream, 3)?;
            let mut grp_launch = self.stream.launch_builder(&self.moe_group_slots);
            grp_launch
                .arg(ids_dev)
                .arg(&s_u32)
                .arg(tile_meta.write())
                .arg(sorted_slots.write())
                .arg(tile_desc.write());
            // SAFETY: `ids_dev` holds `s` expert IDs in `0..256`; outputs match `3`, `s`, and `max_tiles * 4`.
            unsafe {
                grp_launch.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }

            let mut mid_fp8 = workspace::uninit::<u8>(&self.stream, s * intermediate_dim)?;
            let mut mid_scales =
                workspace::uninit::<f32>(&self.stream, s * (intermediate_dim / BLOCK_K))?;
            let gu_jobs = (max_tiles * (intermediate_dim / 128)) as u32;
            let dn_jobs = (max_tiles * (hidden_dim / 128)) as u32;
            let mut gu_launch = self.stream.launch_builder(&self.grouped_gate_up_swiglu_mma);
            gu_launch
                .arg(x_fp8)
                .arg(act_scales)
                .arg(gate_w_ptrs)
                .arg(gate_ws_ptrs)
                .arg(up_w_ptrs)
                .arg(up_ws_ptrs)
                .arg(&sorted_slots)
                .arg(&tile_desc)
                .arg(tile_meta.write())
                .arg(mid_fp8.write())
                .arg(mid_scales.write())
                .arg(&i_u32)
                .arg(&h_u32)
                .arg(&repeats);
            // SAFETY: persistent CTAs steal work from `tile_meta[0]` in tile-fastest order (`16 KiB` dynamic s_a[2]).
            unsafe {
                gu_launch.launch(LaunchConfig {
                    grid_dim: (self.persistent_ctas.min(gu_jobs), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 16384,
                })?;
            }
            let mut dn_launch = self.stream.launch_builder(&self.grouped_down_mma);
            dn_launch
                .arg(&mid_fp8)
                .arg(&mid_scales)
                .arg(down_w_ptrs)
                .arg(down_ws_ptrs)
                .arg(&sorted_slots)
                .arg(&tile_desc)
                .arg(tile_meta.write())
                .arg(down_out.write())
                .arg(&h_u32)
                .arg(&i_u32);
            // SAFETY: persistent CTAs steal work from `tile_meta[1]` in tile-fastest order (`16 KiB` dynamic s_a[2]).
            unsafe {
                dn_launch.launch(LaunchConfig {
                    grid_dim: (self.persistent_ctas.min(dn_jobs), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 16384,
                })?;
            }
        } else {
            let repeats = u32::try_from(top_k)
                .map_err(|_| RuntimeError::Invalid("invalid repeat count".into()))?;
            let mut mid_bf16 = workspace::uninit::<u16>(&self.stream, s * intermediate_dim)?;
            let cfg = LaunchConfig {
                grid_dim: (s as u32, intermediate_dim.div_ceil(8) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: ((hidden_dim / BLOCK_K) * 4 + hidden_dim) as u32,
            };
            let mut launch = self.stream.launch_builder(&self.routed_gate_up_swiglu);
            launch
                .arg(x_fp8)
                .arg(act_scales)
                .arg(gate_w_ptrs)
                .arg(gate_ws_ptrs)
                .arg(up_w_ptrs)
                .arg(up_ws_ptrs)
                .arg(ids_dev)
                .arg(mid_bf16.write())
                .arg(&i_u32)
                .arg(&h_u32)
                .arg(&repeats);
            // SAFETY: `x_fp8[T, K]`, `act_scales[T, K/128]`, pointer tables hold valid device buffers, `mid_bf16[S, N]`.
            unsafe { launch.launch(cfg)? };

            let mut mid_fp8 = workspace::uninit::<u8>(&self.stream, s * intermediate_dim)?;
            let mut mid_scales =
                workspace::uninit::<f32>(&self.stream, s * (intermediate_dim / BLOCK_K))?;
            self.quantize_activations(
                &mid_bf16,
                mid_fp8.write(),
                mid_scales.write(),
                s,
                intermediate_dim,
            )?;

            self.batched_expert_matmul_bf16(
                &mid_fp8,
                &mid_scales,
                down_w_ptrs,
                down_ws_ptrs,
                ids_dev,
                down_out.write(),
                s,
                hidden_dim,
                intermediate_dim,
            )?;
        }
        Ok(down_out)
    }

    /// Fast `M=1` / small-`S` routed MoE path using 8-lane sub-warps and 128-bit `uint4` loads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn routed_down_outputs_m1_fast(
        &self,
        x_fp8: &CudaSlice<u8>,
        act_scales: &CudaSlice<f32>,
        ids_dev: &CudaSlice<i32>,
        top_k_weights_bf16: &CudaSlice<u16>,
        gate_w_ptrs: &CudaSlice<u64>,
        gate_ws_ptrs: &CudaSlice<u64>,
        up_w_ptrs: &CudaSlice<u64>,
        up_ws_ptrs: &CudaSlice<u64>,
        down_w_ptrs: &CudaSlice<u64>,
        down_ws_ptrs: &CudaSlice<u64>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Result<Scratch<u16>> {
        let s = num_tokens
            .checked_mul(top_k)
            .ok_or_else(|| RuntimeError::Invalid("expert count overflow".into()))?;
        if !hidden_dim.is_multiple_of(BLOCK_K) || !intermediate_dim.is_multiple_of(BLOCK_K) {
            return Err(RuntimeError::Invalid(format!(
                "routed MoE requires H={hidden_dim}, I={intermediate_dim} multiples of {BLOCK_K}"
            )));
        }
        if top_k == 0
            || ids_dev.len() != s
            || top_k_weights_bf16.len() != s
            || x_fp8.len() != num_tokens * hidden_dim
            || act_scales.len() != num_tokens * (hidden_dim / BLOCK_K)
        {
            return Err(RuntimeError::Invalid("invalid routed input shape".into()));
        }
        bind_context_once(self.stream.context())?;
        let (h_u32, i_u32) = (hidden_dim as u32, intermediate_dim as u32);
        let repeats = u32::try_from(top_k)
            .map_err(|_| RuntimeError::Invalid("invalid repeat count".into()))?;
        let mut mid_bf16 = workspace::uninit::<u16>(&self.stream, s * intermediate_dim)?;
        let mut gu_launch = self.stream.launch_builder(&self.m1_gate_up_swiglu);
        gu_launch
            .arg(x_fp8)
            .arg(act_scales)
            .arg(gate_w_ptrs)
            .arg(gate_ws_ptrs)
            .arg(up_w_ptrs)
            .arg(up_ws_ptrs)
            .arg(ids_dev)
            .arg(mid_bf16.write())
            .arg(&i_u32)
            .arg(&h_u32)
            .arg(&repeats);
        // SAFETY: `x_fp8[T, H]`, `act_scales[T, H/128]`, pointer tables hold valid device buffers, `mid_bf16[S, I]`.
        unsafe {
            gu_launch.launch(LaunchConfig {
                grid_dim: (s as u32, intermediate_dim.div_ceil(16) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: (hidden_dim + (hidden_dim / BLOCK_K) * 4) as u32,
            })?;
        }

        let mut mid_fp8 = workspace::uninit::<u8>(&self.stream, s * intermediate_dim)?;
        let mut mid_scales =
            workspace::uninit::<f32>(&self.stream, s * (intermediate_dim / BLOCK_K))?;
        self.quantize_activations(
            &mid_bf16,
            mid_fp8.write(),
            mid_scales.write(),
            s,
            intermediate_dim,
        )?;

        let mut down_out = workspace::uninit::<u16>(&self.stream, s * hidden_dim)?;
        let one_u32 = 1u32;
        let mut dn_launch = self.stream.launch_builder(&self.m1_down);
        dn_launch
            .arg(&mid_fp8)
            .arg(&mid_scales)
            .arg(down_w_ptrs)
            .arg(down_ws_ptrs)
            .arg(ids_dev)
            .arg(down_out.write())
            .arg(&h_u32)
            .arg(&i_u32)
            .arg(&one_u32);
        // SAFETY: `mid_fp8[S, I]`, `mid_scales[S, I/128]`, pointer tables hold valid device buffers, `down_out[S, H]`.
        unsafe {
            dn_launch.launch(LaunchConfig {
                grid_dim: (s as u32, hidden_dim.div_ceil(32) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: (intermediate_dim + (intermediate_dim / BLOCK_K) * 4) as u32,
            })?;
        }
        Ok(down_out)
    }

    /// IDs come from the checked host path or the bounded top-8 CUDA kernel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn routed_device(
        &self,
        hidden_states_bf16: &CudaSlice<u16>,
        ids_dev: &CudaSlice<i32>,
        top_k_weights_bf16: &CudaSlice<u16>,
        gate_w_ptrs: &CudaSlice<u64>,
        gate_ws_ptrs: &CudaSlice<u64>,
        up_w_ptrs: &CudaSlice<u64>,
        up_ws_ptrs: &CudaSlice<u64>,
        down_w_ptrs: &CudaSlice<u64>,
        down_ws_ptrs: &CudaSlice<u64>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> Result<Scratch<u16>> {
        let down_out = self.routed_down_outputs(
            hidden_states_bf16,
            ids_dev,
            top_k_weights_bf16,
            gate_w_ptrs,
            gate_ws_ptrs,
            up_w_ptrs,
            up_ws_ptrs,
            down_w_ptrs,
            down_ws_ptrs,
            num_tokens,
            top_k,
            hidden_dim,
            intermediate_dim,
        )?;
        let mut final_out = workspace::uninit::<u16>(&self.stream, num_tokens * hidden_dim)?;
        self.expert_weighted_sum(
            &down_out,
            top_k_weights_bf16,
            final_out.write(),
            num_tokens,
            top_k,
            hidden_dim,
        )?;
        Ok(final_out)
    }
}

/// CPU reference: `Y[M, N] = X[M, K] @ W[N, K]^T` in BF16 with F32 accumulation.
pub fn cpu_bf16_gemm_nt(x: &[u16], w: &[u16], m: usize, n: usize, k: usize) -> Vec<u16> {
    let mut out = vec![0u16; m * n];
    for i in 0..m {
        let x_row = &x[i * k..(i + 1) * k];
        for j in 0..n {
            let w_row = &w[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for (&xb, &wb) in x_row.iter().zip(w_row) {
                acc += bf16_to_f32(xb) * bf16_to_f32(wb);
            }
            out[i * n + j] = f32_to_bf16_rne(acc);
        }
    }
    out
}

/// CPU reference matching `tools/target/ref/smoke_fp8.py` `quant_act(x) @ dequant(w, s).T`.
pub fn cpu_fp8_block128_emulated_nt(
    x_bf16: &[u16],
    w_fp8: &[u8],
    w_scale_inv: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<u16> {
    let num_kb = k / BLOCK_K;
    let mut x_q = vec![0.0f32; m * k];
    let mut x_scales = vec![0.0f32; m * num_kb];
    for row in 0..m {
        for kb in 0..num_kb {
            let start = row * k + kb * BLOCK_K;
            let mut amax = 1e-12f32;
            for &b in &x_bf16[start..start + BLOCK_K] {
                amax = amax.max(bf16_to_f32(b).abs());
            }
            let scale = amax * (1.0f32 / 448.0);
            x_scales[row * num_kb + kb] = scale;
            for col in 0..BLOCK_K {
                let v = bf16_to_f32(x_bf16[start + col]);
                let q = f32_to_fp8_e4m3_rne((v / scale).clamp(-448.0, 448.0));
                x_q[start + col] = fp8_e4m3_to_f32(q);
            }
        }
    }
    let mut out = vec![0u16; m * n];
    for i in 0..m {
        let xr = &x_q[i * k..(i + 1) * k];
        for j in 0..n {
            let wr = &w_fp8[j * k..(j + 1) * k];
            let ws = &w_scale_inv[(j / BLOCK_K) * num_kb..(j / BLOCK_K + 1) * num_kb];
            let mut acc = 0.0f32;
            for (kb, &scale) in ws.iter().enumerate() {
                let off = kb * BLOCK_K;
                let mut dot = 0.0f32;
                for c in 0..BLOCK_K {
                    dot += xr[off + c] * fp8_e4m3_to_f32(wr[off + c]);
                }
                // Apply both scales after the unscaled FP8 block dot product.
                acc += dot * x_scales[i * num_kb + kb] * scale;
            }
            out[i * n + j] = f32_to_bf16_rne(acc);
        }
    }
    out
}

/// CPU reference WITHOUT activation quantization (`x.float() @ dequant(w, s).T`).
pub fn cpu_fp8_block128_noact_nt(
    x_bf16: &[u16],
    w_fp8: &[u8],
    w_scale_inv: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<u16> {
    let num_kb = k / BLOCK_K;
    let mut out = vec![0u16; m * n];
    for i in 0..m {
        let xr = &x_bf16[i * k..(i + 1) * k];
        for j in 0..n {
            let wr = &w_fp8[j * k..(j + 1) * k];
            let ws = &w_scale_inv[(j / BLOCK_K) * num_kb..(j / BLOCK_K + 1) * num_kb];
            let mut acc = 0.0f32;
            for (kb, &scale) in ws.iter().enumerate() {
                let off = kb * BLOCK_K;
                let mut dot = 0.0f32;
                for c in 0..BLOCK_K {
                    dot += bf16_to_f32(xr[off + c]) * fp8_e4m3_to_f32(wr[off + c]);
                }
                acc += dot * scale;
            }
            out[i * n + j] = f32_to_bf16_rne(acc);
        }
    }
    out
}

pub fn cpu_swiglu_bf16(gate: &[u16], up: &[u16]) -> Vec<u16> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up)
        .map(|(&g_b, &u_b)| {
            let g = bf16_to_f32(g_b);
            let u = bf16_to_f32(u_b);
            let silu = bf16_to_f32(f32_to_bf16_rne(g / (1.0 + (-g).exp())));
            f32_to_bf16_rne(silu * u)
        })
        .collect()
}

/// CPU `FP8Experts` reference with dynamic activation quantization.
#[allow(clippy::too_many_arguments)]
pub fn cpu_routed_experts_emulated(
    hidden_bf16: &[u16],
    top_k_indices: &[usize],
    top_k_weights_bf16: &[u16],
    experts_gate: &[(&[u8], &[f32])],
    experts_up: &[(&[u8], &[f32])],
    experts_down: &[(&[u8], &[f32])],
    num_tokens: usize,
    top_k: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        let x = &hidden_bf16[t * hidden_dim..(t + 1) * hidden_dim];
        let mut accum = vec![0.0f32; hidden_dim];
        for k in 0..top_k {
            let e = top_k_indices[t * top_k + k];
            let (gw, gs) = experts_gate[e];
            let (uw, us) = experts_up[e];
            let (dw, ds) = experts_down[e];
            let g = cpu_fp8_block128_emulated_nt(x, gw, gs, 1, intermediate_dim, hidden_dim);
            let u = cpu_fp8_block128_emulated_nt(x, uw, us, 1, intermediate_dim, hidden_dim);
            let mid = cpu_swiglu_bf16(&g, &u);
            let down = cpu_fp8_block128_emulated_nt(&mid, dw, ds, 1, hidden_dim, intermediate_dim);
            let w = bf16_to_f32(top_k_weights_bf16[t * top_k + k]);
            for h in 0..hidden_dim {
                let weighted = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(down[h]) * w));
                accum[h] += weighted;
            }
        }
        for h in 0..hidden_dim {
            out[t * hidden_dim + h] = f32_to_bf16_rne(accum[h]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::diff_bf16;

    #[test]
    fn cpu_fp8_emulated_and_noact_diverge_on_outliers() {
        let k = 128;
        let n = 128;
        let mut x = vec![f32_to_bf16_rne(0.05); k];
        x[0] = f32_to_bf16_rne(400.0); // large outlier in block 0 shrinks FP8 resolution for small cols
        x[1] = f32_to_bf16_rne(-400.0); // cancel the two outliers in the dot product
        let w = vec![0x38u8; n * k]; // 1.0 in E4M3
        let ws = vec![1.0f32; (n / 128) * (k / 128)];
        let emu = cpu_fp8_block128_emulated_nt(&x, &w, &ws, 1, n, k);
        let noact = cpu_fp8_block128_noact_nt(&x, &w, &ws, 1, n, k);
        let d = diff_bf16(&noact, &emu).unwrap();
        assert!(d.rel_l2 > 0.0024);
    }

    #[test]
    #[ignore = "requires one CUDA GPU, cuBLASLt, and NVRTC"]
    fn gpu_bf16_and_fp8_block128_match_cpu_references()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let mut bf16_gemm = Bf16Gemm::new(stream.clone())?;
        let fp8_gemm = Fp8BlockGemm::new(&ctx, stream.clone())?;

        // Deterministic BF16 GEMM (M=17, N=128, K=256).
        let (m, n, k) = (17usize, 128usize, 256usize);
        let x_host: Vec<u16> = (0..m * k)
            .map(|i| f32_to_bf16_rne(((i as i32 % 29) - 14) as f32 * 0.125))
            .collect();
        let w_host: Vec<u16> = (0..n * k)
            .map(|i| f32_to_bf16_rne(((i as i32 % 23) - 11) as f32 * 0.0625))
            .collect();
        let x_dev = stream.clone_htod(&x_host)?;
        let w_dev = stream.clone_htod(&w_host)?;
        let mut y_dev = stream.alloc_zeros::<u16>(m * n)?;
        bf16_gemm.matmul_nt(&x_dev, &w_dev, &mut y_dev, m, n, k)?;
        let y_gpu = stream.clone_dtoh(&y_dev)?;
        stream.synchronize()?;
        let y_cpu = cpu_bf16_gemm_nt(&x_host, &w_host, m, n, k);
        let d_bf16 = diff_bf16(&y_gpu, &y_cpu)?;
        assert!(d_bf16.rel_l2 < 1e-4, "bf16 diff={d_bf16:?}");

        // Reuse a shape with different buffers, then request another reduction.
        let zeros = stream.alloc_zeros::<u16>(m * k)?;
        bf16_gemm.matmul_nt(&zeros, &w_dev, &mut y_dev, m, n, k)?;
        assert_eq!(stream.clone_dtoh(&y_dev)?, vec![0; m * n]);
        assert_eq!(bf16_gemm.plans.len(), 1);
        bf16_gemm.matmul_with_reduction(
            &x_dev,
            &w_dev,
            &mut y_dev,
            m,
            n,
            k,
            Reduction::LibraryDefault,
        )?;
        assert_eq!(bf16_gemm.plans.len(), 2);

        // Verify 110-SM M=1 fast BF16 GEMV across r1 (N<=2048), r2 (2048<N<=8192), r4 (N>8192) and fused shared gate/up/logit.
        for f in [
            &bf16_gemm.gemv_r1,
            &bf16_gemm.gemv_r2,
            &bf16_gemm.gemv_r4,
            &bf16_gemm.shared_m1_gate_up_logit,
        ] {
            assert_eq!(
                f.get_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                )?,
                0,
                "bf16_gemv_m1 or shared_m1_gate_up_logit spilled to local memory"
            );
        }
        {
            let (h_s, i_s) = (2048usize, 512usize);
            let x_s: Vec<u16> = (0..h_s)
                .map(|i| f32_to_bf16_rne(((i as i32 % 23) - 11) as f32 * 0.0625))
                .collect();
            let wg_s: Vec<u16> = (0..i_s * h_s)
                .map(|i| f32_to_bf16_rne(((i as i32 % 17) - 8) as f32 * 0.03125))
                .collect();
            let wu_s: Vec<u16> = (0..i_s * h_s)
                .map(|i| f32_to_bf16_rne(((i as i32 % 19) - 9) as f32 * 0.03125))
                .collect();
            let wl_s: Vec<u16> = (0..h_s)
                .map(|i| f32_to_bf16_rne(((i as i32 % 13) - 6) as f32 * 0.0625))
                .collect();
            let dx_s = stream.clone_htod(&x_s)?;
            let dwg_s = stream.clone_htod(&wg_s)?;
            let dwu_s = stream.clone_htod(&wu_s)?;
            let dwl_s = stream.clone_htod(&wl_s)?;
            let mut mid_fused = stream.alloc_zeros::<u16>(i_s)?;
            let mut log_fused = stream.alloc_zeros::<u16>(1)?;
            bf16_gemm.shared_gate_up_swiglu_logit_rows(
                &dx_s,
                &dwg_s,
                &dwu_s,
                &dwl_s,
                &mut mid_fused,
                &mut log_fused,
                1,
                i_s,
                h_s,
            )?;
            let mut g_sep = stream.alloc_zeros::<u16>(i_s)?;
            let mut u_sep = stream.alloc_zeros::<u16>(i_s)?;
            let mut mid_sep = stream.alloc_zeros::<u16>(i_s)?;
            let mut log_sep = stream.alloc_zeros::<u16>(1)?;
            bf16_gemm.matmul_m1_fast(&dx_s, &dwg_s, &mut g_sep, i_s, h_s)?;
            bf16_gemm.matmul_m1_fast(&dx_s, &dwu_s, &mut u_sep, i_s, h_s)?;
            fp8_gemm.swiglu_separate(&g_sep, &u_sep, &mut mid_sep, 1, i_s)?;
            bf16_gemm.matmul_m1_fast(&dx_s, &dwl_s, &mut log_sep, 1, h_s)?;
            assert_eq!(stream.clone_dtoh(&mid_fused)?, stream.clone_dtoh(&mid_sep)?);
            assert_eq!(stream.clone_dtoh(&log_fused)?, stream.clone_dtoh(&log_sep)?);
        }
        assert_eq!(
            fp8_gemm.moe_group_slots.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "moe_group_slots_256 spilled to local memory"
        );
        for (n1, k1) in [
            (128usize, 256usize),
            (2056usize, 256usize),
            (8200usize, 256usize),
        ] {
            let x1: Vec<u16> = (0..k1)
                .map(|i| f32_to_bf16_rne(((i as i32 % 23) - 11) as f32 * 0.0625))
                .collect();
            let w1: Vec<u16> = (0..n1 * k1)
                .map(|i| f32_to_bf16_rne(((i as i32 % 19) - 9) as f32 * 0.0625))
                .collect();
            let dx1 = stream.clone_htod(&x1)?;
            let dw1 = stream.clone_htod(&w1)?;
            let mut dy1 = stream.alloc_zeros::<u16>(n1)?;
            bf16_gemm.matmul_m1_fast(&dx1, &dw1, &mut dy1, n1, k1)?;
            stream.synchronize()?;
            let got1 = stream.clone_dtoh(&dy1)?;
            let want1 = cpu_bf16_gemm_nt(&x1, &w1, 1, n1, k1);
            let d1 = diff_bf16(&got1, &want1)?;
            assert!(d1.rel_l2 < 1e-5, "matmul_m1_fast N={n1} K={k1} diff={d1:?}");
        }

        // Deterministic FP8 block-128 GEMM (M=17, N=512, K=2048 matching `smoke-gemm/synthetic.fp8`).
        let (n_fp8, k_fp8) = (512usize, 2048usize);
        let x_fp8_host: Vec<u16> = (0..m * k_fp8)
            .map(|i| f32_to_bf16_rne(((i as i32 % 29) - 14) as f32 * 0.125))
            .collect();
        let w_fp8_host: Vec<u8> = (0..n_fp8 * k_fp8)
            .map(|i| f32_to_fp8_e4m3_rne(((i as i32 % 19) - 9) as f32 * 0.25))
            .collect();
        let ws_host: Vec<f32> = (0..(n_fp8 / 128) * (k_fp8 / 128))
            .map(|i| 0.0625 * ((i % 5) + 1) as f32)
            .collect();
        let x_fp8_dev = stream.clone_htod(&x_fp8_host)?;
        let w_fp8_dev = stream.clone_htod(&w_fp8_host)?;
        let ws_dev = stream.clone_htod(&ws_host)?;
        let mut y_fp8_dev = stream.alloc_zeros::<u16>(m * n_fp8)?;
        fp8_gemm.matmul_bf16(
            &x_fp8_dev,
            &w_fp8_dev,
            &ws_dev,
            &mut y_fp8_dev,
            m,
            n_fp8,
            k_fp8,
        )?;
        let y_fp8_gpu = stream.clone_dtoh(&y_fp8_dev)?;
        stream.synchronize()?;
        let y_fp8_cpu =
            cpu_fp8_block128_emulated_nt(&x_fp8_host, &w_fp8_host, &ws_host, m, n_fp8, k_fp8);
        assert_eq!(y_fp8_gpu, y_fp8_cpu, "synthetic.fp8 must stay bit-exact");

        // Verify fused `expert_weighted_sum_merge` is bit-identical to two-pass sum + merge.
        let (t_m, k_m, h_m) = (3usize, 8usize, 2048usize);
        let d_m: Vec<u16> = (0..t_m * k_m * h_m)
            .map(|i| f32_to_bf16_rne(((i as i32 % 31) - 15) as f32 * 0.0625))
            .collect();
        let tw_m: Vec<u16> = (0..t_m * k_m)
            .map(|i| f32_to_bf16_rne(0.1 + (i % 5) as f32 * 0.05))
            .collect();
        let sh_m: Vec<u16> = (0..t_m * h_m)
            .map(|i| f32_to_bf16_rne(((i as i32 % 23) - 11) as f32 * 0.03125))
            .collect();
        let gl_m: Vec<u16> = vec![
            f32_to_bf16_rne(-0.4),
            f32_to_bf16_rne(0.7),
            f32_to_bf16_rne(0.0),
        ];
        let d_m_dev = stream.clone_htod(&d_m)?;
        let tw_m_dev = stream.clone_htod(&tw_m)?;
        let sh_m_dev = stream.clone_htod(&sh_m)?;
        let gl_m_dev = stream.clone_htod(&gl_m)?;
        let mut r_m_dev = stream.alloc_zeros::<u16>(t_m * h_m)?;
        let mut sep_out_dev = stream.alloc_zeros::<u16>(t_m * h_m)?;
        let mut fused_out_dev = stream.alloc_zeros::<u16>(t_m * h_m)?;
        fp8_gemm.expert_weighted_sum(&d_m_dev, &tw_m_dev, &mut r_m_dev, t_m, k_m, h_m)?;
        fp8_gemm.merge_routed_shared(&r_m_dev, &sh_m_dev, &gl_m_dev, &mut sep_out_dev, t_m, h_m)?;
        fp8_gemm.expert_weighted_sum_merge(
            &d_m_dev,
            &tw_m_dev,
            &sh_m_dev,
            &gl_m_dev,
            &mut fused_out_dev,
            t_m,
            k_m,
            h_m,
        )?;
        assert_eq!(
            stream.clone_dtoh(&fused_out_dev)?,
            stream.clone_dtoh(&sep_out_dev)?
        );

        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires one CUDA GPU and NVRTC"]
    fn gpu_fp8_decodes_all_finite_bytes_in_each_lane() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let fp8 = Fp8BlockGemm::new(&ctx, stream.clone())?;
        // Unit activation scale. Put every finite encoding in each byte of a
        // packed load, with different neighbours to detect lane permutations.
        let (m, n, k) = (4, 256, 128);
        let mut x = vec![0u16; m * k];
        for i in 0..m {
            x[i * k + i] = f32_to_bf16_rne(448.);
        }
        let mut w = vec![0u8; n * k];
        for (row, values) in w.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            for (i, v) in values[..m].iter_mut().enumerate() {
                let b = (row + 19 * i) as u8;
                *v = if b & 127 == 127 { 0 } else { b };
            }
        }
        let scales = [1., 1.];
        let mut y = stream.alloc_zeros::<u16>(m * n)?;
        fp8.matmul_bf16(
            &stream.clone_htod(&x)?,
            &stream.clone_htod(&w)?,
            &stream.clone_htod(&scales)?,
            &mut y,
            m,
            n,
            k,
        )?;
        assert_eq!(
            stream.clone_dtoh(&y)?,
            cpu_fp8_block128_emulated_nt(&x, &w, &scales, m, n, k)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires one CUDA GPU and NVRTC"]
    fn gpu_fused_routed_experts_match_cpu_bit_exact() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let fp8 = Fp8BlockGemm::new(&ctx, stream.clone())?;

        for (num_tokens, top_k, hidden_dim, inter_dim) in [(1, 2, 256, 128), (3, 4, 2048, 1024)] {
            let experts = 4usize;
            let x_host: Vec<u16> = (0..num_tokens * hidden_dim)
                .map(|i| f32_to_bf16_rne(((i * 7 % 29) as f32 - 14.0) * 0.0625))
                .collect();
            let ids: Vec<i32> = (0..num_tokens * top_k)
                .map(|s| ((s * 3 + 1) % experts) as i32)
                .collect();
            let ids_usize: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            let weights_host: Vec<u16> = (0..num_tokens * top_k)
                .map(|i| f32_to_bf16_rne(0.125 + (i % 4) as f32 * 0.0625))
                .collect();
            let make_proj = |rows: usize, cols: usize, salt: usize| {
                let mut w_devs = Vec::new();
                let mut ws_devs = Vec::new();
                let mut w_hosts = Vec::new();
                let mut ws_hosts = Vec::new();
                let mut w_ptrs = Vec::new();
                let mut ws_ptrs = Vec::new();
                for e in 0..experts {
                    let w: Vec<u8> = (0..rows * cols)
                        .map(|i| {
                            f32_to_fp8_e4m3_rne((((i + e * 17 + salt) % 19) as f32 - 9.0) * 0.125)
                        })
                        .collect();
                    let ws: Vec<f32> = (0..(rows / 128) * (cols / 128))
                        .map(|i| 0.25 + ((i + e) % 3) as f32 * 0.125)
                        .collect();
                    let wd = stream.clone_htod(&w)?;
                    let wsd = stream.clone_htod(&ws)?;
                    w_ptrs.push(wd.device_ptr(&stream).0);
                    ws_ptrs.push(wsd.device_ptr(&stream).0);
                    w_hosts.push(w);
                    ws_hosts.push(ws);
                    w_devs.push(wd);
                    ws_devs.push(wsd);
                }
                let w_ptrs_dev = stream.clone_htod(&w_ptrs)?;
                let ws_ptrs_dev = stream.clone_htod(&ws_ptrs)?;
                Ok::<_, RuntimeError>((w_devs, ws_devs, w_hosts, ws_hosts, w_ptrs_dev, ws_ptrs_dev))
            };
            let (_gd, _gsd, gh, gsh, gptrs, gsptrs) = make_proj(inter_dim, hidden_dim, 1)?;
            let (_ud, _usd, uh, ush, uptrs, usptrs) = make_proj(inter_dim, hidden_dim, 5)?;
            let (_dd, _dsd, dh, dsh, dptrs, dsptrs) = make_proj(hidden_dim, inter_dim, 9)?;

            let x_dev = stream.clone_htod(&x_host)?;
            let weights_dev = stream.clone_htod(&weights_host)?;
            let got_dev = fp8.run_routed_experts(
                &x_dev,
                &ids,
                &weights_dev,
                &gptrs,
                &gsptrs,
                &uptrs,
                &usptrs,
                &dptrs,
                &dsptrs,
                num_tokens,
                top_k,
                hidden_dim,
                inter_dim,
            )?;
            let got = stream.clone_dtoh(&got_dev)?;
            let g_refs: Vec<(&[u8], &[f32])> = gh
                .iter()
                .zip(&gsh)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let u_refs: Vec<(&[u8], &[f32])> = uh
                .iter()
                .zip(&ush)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let d_refs: Vec<(&[u8], &[f32])> = dh
                .iter()
                .zip(&dsh)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let want = cpu_routed_experts_emulated(
                &x_host,
                &ids_usize,
                &weights_host,
                &g_refs,
                &u_refs,
                &d_refs,
                num_tokens,
                top_k,
                hidden_dim,
                inter_dim,
            );
            assert_eq!(got, want);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires one CUDA GPU and NVRTC"]
    fn gpu_grouped_mma_routed_experts_within_tolerance() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let fp8 = Fp8BlockGemm::new(&ctx, stream.clone())?;
        for (name, f) in [
            (
                "fp8_grouped_gate_up_swiglu_quant_mma",
                &fp8.grouped_gate_up_swiglu_mma,
            ),
            ("fp8_grouped_down_mma_bf16", &fp8.grouped_down_mma),
        ] {
            let local_bytes = f.get_attribute(
                cu_sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
            )?;
            let num_regs =
                f.get_attribute(cu_sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            assert_eq!(local_bytes, 0, "{name} spilled to local memory");
            assert!(
                num_regs <= 128,
                "{name} used {num_regs} > 128 registers (breaks 2 CTAs/SM occupancy)"
            );
        }
        if !fp8.has_fp8_mma {
            return Ok(());
        }
        assert_eq!(
            fp8.grouped_gate_up_swiglu_mma.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "fp8_grouped_gate_up_swiglu_quant_mma spilled to local memory"
        );
        assert_eq!(
            fp8.grouped_down_mma.get_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            )?,
            0,
            "fp8_grouped_down_mma_bf16 spilled to local memory"
        );
        for (name, f) in [
            ("fp8_m1_gate_up_swiglu_bf16", &fp8.m1_gate_up_swiglu),
            ("fp8_m1_down_bf16", &fp8.m1_down),
        ] {
            assert_eq!(
                f.get_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                )?,
                0,
                "{name} spilled to local memory"
            );
        }

        // Verify `routed_down_outputs_m1_fast` + `expert_weighted_sum` matches `cpu_routed_experts_emulated` at M=1.
        {
            let (num_tokens, top_k, hidden_dim, inter_dim) = (1usize, 8usize, 2048usize, 512usize);
            let experts = 8usize;
            let x_host: Vec<u16> = (0..num_tokens * hidden_dim)
                .map(|i| f32_to_bf16_rne(((i * 11 % 29) as f32 - 14.0) * 0.0625))
                .collect();
            let ids: Vec<i32> = (0..top_k).map(|s| s as i32).collect();
            let ids_usize: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            let weights_host: Vec<u16> = (0..top_k)
                .map(|i| f32_to_bf16_rne(0.1 + (i % 4) as f32 * 0.05))
                .collect();
            let make_proj = |rows: usize, cols: usize, salt: usize| {
                let mut w_devs = Vec::new();
                let mut ws_devs = Vec::new();
                let mut w_hosts = Vec::new();
                let mut ws_hosts = Vec::new();
                let mut w_ptrs = Vec::new();
                let mut ws_ptrs = Vec::new();
                for e in 0..experts {
                    let w: Vec<u8> = (0..rows * cols)
                        .map(|i| {
                            f32_to_fp8_e4m3_rne((((i + e * 13 + salt) % 19) as f32 - 9.0) * 0.125)
                        })
                        .collect();
                    let ws: Vec<f32> = (0..(rows / 128) * (cols / 128))
                        .map(|i| 0.25 + ((i + e) % 3) as f32 * 0.125)
                        .collect();
                    let wd = stream.clone_htod(&w)?;
                    let wsd = stream.clone_htod(&ws)?;
                    w_ptrs.push(wd.device_ptr(&stream).0);
                    ws_ptrs.push(wsd.device_ptr(&stream).0);
                    w_hosts.push(w);
                    ws_hosts.push(ws);
                    w_devs.push(wd);
                    ws_devs.push(wsd);
                }
                let w_ptrs_dev = stream.clone_htod(&w_ptrs)?;
                let ws_ptrs_dev = stream.clone_htod(&ws_ptrs)?;
                Ok::<_, RuntimeError>((w_devs, ws_devs, w_hosts, ws_hosts, w_ptrs_dev, ws_ptrs_dev))
            };
            let (_gd, _gsd, gh, gsh, gptrs, gsptrs) = make_proj(inter_dim, hidden_dim, 3)?;
            let (_ud, _usd, uh, ush, uptrs, usptrs) = make_proj(inter_dim, hidden_dim, 7)?;
            let (_dd, _dsd, dh, dsh, dptrs, dsptrs) = make_proj(hidden_dim, inter_dim, 11)?;

            let x_dev = stream.clone_htod(&x_host)?;
            let ids_dev = stream.clone_htod(&ids)?;
            let weights_dev = stream.clone_htod(&weights_host)?;
            let mut x_fp8 = stream.alloc_zeros::<u8>(hidden_dim)?;
            let mut act_scales = stream.alloc_zeros::<f32>(hidden_dim / BLOCK_K)?;
            fp8.quantize_activations(&x_dev, &mut x_fp8, &mut act_scales, 1, hidden_dim)?;
            let down_out = fp8.routed_down_outputs_m1_fast(
                &x_fp8,
                &act_scales,
                &ids_dev,
                &weights_dev,
                &gptrs,
                &gsptrs,
                &uptrs,
                &usptrs,
                &dptrs,
                &dsptrs,
                num_tokens,
                top_k,
                hidden_dim,
                inter_dim,
            )?;
            let mut final_out = stream.alloc_zeros::<u16>(hidden_dim)?;
            fp8.expert_weighted_sum(
                &down_out,
                &weights_dev,
                &mut final_out,
                num_tokens,
                top_k,
                hidden_dim,
            )?;
            let got = stream.clone_dtoh(&final_out)?;
            stream.synchronize()?;
            ctx.check_err()?;

            let g_refs: Vec<(&[u8], &[f32])> = gh
                .iter()
                .zip(&gsh)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let u_refs: Vec<(&[u8], &[f32])> = uh
                .iter()
                .zip(&ush)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let d_refs: Vec<(&[u8], &[f32])> = dh
                .iter()
                .zip(&dsh)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let want = cpu_routed_experts_emulated(
                &x_host,
                &ids_usize,
                &weights_host,
                &g_refs,
                &u_refs,
                &d_refs,
                num_tokens,
                top_k,
                hidden_dim,
                inter_dim,
            );
            let d = diff_bf16(&got, &want)?;
            assert!(d.rel_l2 < 1e-5, "routed_down_outputs_m1_fast diff={d:?}");
        }

        // Cover 1..32, 33..64, 65..96, 97..128, and >128 (multi-tile) rows/expert, empty experts, E=32 and E=256.
        for (num_tokens, experts, top_k, hidden_dim, inter_dim) in [
            (256usize, 32usize, 8usize, 512usize, 256usize),
            (300usize, 256usize, 4usize, 512usize, 256usize),
        ] {
            let x_host: Vec<u16> = (0..num_tokens * hidden_dim)
                .map(|i| f32_to_bf16_rne((((i * 7 + i / hidden_dim) % 29) as f32 - 14.0) * 0.0625))
                .collect();
            // Force diverse bucket sizes (135 multi-tile, 105, 53, 19) and empty experts.
            let ids: Vec<i32> = (0..num_tokens * top_k)
                .map(|s| {
                    if experts == 256 {
                        if s < 135 * top_k && s % top_k == 0 {
                            3
                        } else if s < 105 * top_k && s % top_k == 1 {
                            7
                        } else if s < 53 * top_k && s % top_k == 2 {
                            11
                        } else if s < 19 * top_k && s % top_k == 3 {
                            15
                        } else {
                            let base = (s * 3 + (s / top_k) + 20) % 240;
                            if base == 3 || base == 7 || base == 11 || base == 15 {
                                (base + 1) as i32
                            } else {
                                base as i32
                            }
                        }
                    } else {
                        ((s * 3 + (s / top_k)) % (experts.saturating_sub(2).max(1))) as i32
                    }
                })
                .collect();
            let ids_usize: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            let weights_host: Vec<u16> = (0..num_tokens * top_k)
                .map(|i| f32_to_bf16_rne(0.125 + (i % 4) as f32 * 0.0625))
                .collect();
            let make_proj = |rows: usize, cols: usize, salt: usize| {
                let mut w_devs = Vec::new();
                let mut ws_devs = Vec::new();
                let mut w_hosts = Vec::new();
                let mut ws_hosts = Vec::new();
                let mut w_ptrs = Vec::new();
                let mut ws_ptrs = Vec::new();
                for e in 0..experts {
                    let w: Vec<u8> = (0..rows * cols)
                        .map(|i| {
                            f32_to_fp8_e4m3_rne((((i + e * 17 + salt) % 19) as f32 - 9.0) * 0.125)
                        })
                        .collect();
                    let ws: Vec<f32> = (0..(rows / 128) * (cols / 128))
                        .map(|i| 0.25 + ((i + e) % 3) as f32 * 0.125)
                        .collect();
                    let wd = stream.clone_htod(&w)?;
                    let wsd = stream.clone_htod(&ws)?;
                    w_ptrs.push(wd.device_ptr(&stream).0);
                    ws_ptrs.push(wsd.device_ptr(&stream).0);
                    w_hosts.push(w);
                    ws_hosts.push(ws);
                    w_devs.push(wd);
                    ws_devs.push(wsd);
                }
                let w_ptrs_dev = stream.clone_htod(&w_ptrs)?;
                let ws_ptrs_dev = stream.clone_htod(&ws_ptrs)?;
                Ok::<_, RuntimeError>((w_devs, ws_devs, w_hosts, ws_hosts, w_ptrs_dev, ws_ptrs_dev))
            };
            let (_gd, _gsd, gh, gsh, gptrs, gsptrs) = make_proj(inter_dim, hidden_dim, 1)?;
            let (_ud, _usd, uh, ush, uptrs, usptrs) = make_proj(inter_dim, hidden_dim, 5)?;
            let (_dd, _dsd, dh, dsh, dptrs, dsptrs) = make_proj(hidden_dim, inter_dim, 9)?;

            let x_dev = stream.clone_htod(&x_host)?;
            let weights_dev = stream.clone_htod(&weights_host)?;
            let got_dev = fp8.run_routed_experts(
                &x_dev,
                &ids,
                &weights_dev,
                &gptrs,
                &gsptrs,
                &uptrs,
                &usptrs,
                &dptrs,
                &dsptrs,
                num_tokens,
                top_k,
                hidden_dim,
                inter_dim,
            )?;
            let got = stream.clone_dtoh(&got_dev)?;
            stream.synchronize()?;
            ctx.check_err()?;

            let g_refs: Vec<(&[u8], &[f32])> = gh
                .iter()
                .zip(&gsh)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let u_refs: Vec<(&[u8], &[f32])> = uh
                .iter()
                .zip(&ush)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let d_refs: Vec<(&[u8], &[f32])> = dh
                .iter()
                .zip(&dsh)
                .map(|(w, s)| (w.as_slice(), s.as_slice()))
                .collect();
            let want = cpu_routed_experts_emulated(
                &x_host,
                &ids_usize,
                &weights_host,
                &g_refs,
                &u_refs,
                &d_refs,
                num_tokens,
                top_k,
                hidden_dim,
                inter_dim,
            );
            let d = diff_bf16(&got, &want)?;
            assert!(
                d.rel_l2 < 0.0024 && d.peak < 0.0124,
                "grouped mma routed moe exceeded tolerance for T={num_tokens}, E={experts}: {d:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_rows_match_single_rows_bit_exact() -> Result<()> {
        use crate::step::testing::noise;
        let ctx = CudaContext::new(0)?;
        let s = ctx.new_stream()?;
        let mut ops = Bf16Gemm::new(s.clone())?;
        for f in ops.gemv_rows.iter().flatten() {
            let local =
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
            assert_eq!(f.get_attribute(local)?, 0, "spilled to local memory");
        }
        // Every kernel, and output counts that do not fill the last block.
        for (n, k) in [
            (32, 2048),
            (254, 2048),
            (2048, 4096),
            (2052, 2048),
            (8192, 2048),
            (8200, 256),
            (8192, 256),
            (256, 8192),
            (4, 8192),
        ] {
            let w = noise(&s, n * k, (n + k) as u64)?;
            for m in [1, 2, 3, 4, 5, 8, 16] {
                let x = noise(&s, m * k, m as u64)?;
                let mut all = s.alloc_zeros::<u16>(m * n + 1)?;
                ops.matmul_rows(&x, &w, &mut all, m, n, k)?;
                let all = s.clone_dtoh(&all)?;
                assert_eq!(all[m * n], 0);
                for row in 0..m {
                    let mut one = s.alloc_zeros::<u16>(k)?;
                    s.memcpy_dtod(&x.slice(row * k..(row + 1) * k), &mut one)?;
                    let mut y = s.alloc_zeros::<u16>(n)?;
                    ops.matmul_m1_fast(&one, &w, &mut y, n, k)?;
                    let y = s.clone_dtoh(&y)?;
                    assert!(y.iter().any(|v| v & 0x7fff != 0));
                    assert!(all[row * n..][..n] == y, "N={n} K={k} M={m} row={row}");
                }
            }
        }
        // The products of the mixers, which once went through cuBLASLt for one row.
        let (stream, off) = (&s, crate::replay::diff_bf16);
        for (n, k, reduction) in [
            (4, 8192, Reduction::LibraryDefault),
            (256, 8192, Reduction::LibraryDefault),
            (8192, 256, Reduction::Fp32),
        ] {
            let w = noise(stream, n * k, (n + k) as u64)?;
            let x = noise(stream, k, 1)?;
            let wide = |x: &CudaSlice<u16>| -> Result<Vec<f64>> {
                let x = stream.clone_dtoh(x)?;
                Ok(x.iter().map(|&v| bf16_to_f32(v).into()).collect())
            };
            let (wh, xh) = (wide(&w)?, wide(&x)?);
            let dot = |w: &[f64]| w.iter().zip(&xh).map(|(w, x)| w * x).sum::<f64>();
            let want: Vec<u16> = wh
                .chunks(k)
                .map(|w| f32_to_bf16_rne(dot(w) as f32))
                .collect();
            let (mut a, mut b) = (stream.alloc_zeros(n)?, stream.alloc_zeros(n)?);
            ops.matmul_rows(&x, &w, &mut a, 1, n, k)?;
            ops.matmul_with_reduction(&x, &w, &mut b, 1, n, k, reduction)?;
            let (a, b) = (stream.clone_dtoh(&a)?, stream.clone_dtoh(&b)?);
            let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
            let (a, b) = (off(&a, &want)?.rel_l2, off(&b, &want)?.rel_l2);
            println!("N={n} K={k}: {differ} of {n} differ, error {a:e}, cuBLASLt {b:e}");
            assert!(a < 1e-3, "{a:e}");
        }
        Ok(())
    }
}
