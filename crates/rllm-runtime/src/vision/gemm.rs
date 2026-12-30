//! `y[m, n] = x[m, k] @ w[n, k]^T (+ bias)` in BF16 by cuBLASLt, on raw addresses so that the
//! encoder can work on rows of its own buffers. As `crate::gemm::Bf16Gemm`: float32 compute,
//! float32 reduction of split sums, and the algorithm cuBLASLt picks for the 70 SMs of the RTX
//! 5070 Ti that the answers were made on, on every card. The bias is added before the one
//! rounding, as torch's `F.linear` does with the epilogue of cuBLASLt.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem;
use std::sync::Arc;

use cudarc::cublaslt::{result as lt, sys};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};

use crate::Result;
use crate::gemm::bind_context_once;

/// SMs of the reference card; see `crate::gemm`.
const REFERENCE_SM_COUNT: i32 = 70;

struct Plan {
    desc: sys::cublasLtMatmulDesc_t,
    layouts: [sys::cublasLtMatrixLayout_t; 3],
    algo: sys::cublasLtMatmulAlgo_t,
}

impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: created below and destroyed once.
        unsafe {
            for layout in self.layouts {
                let _ = lt::destroy_matrix_layout(layout);
            }
            let _ = lt::destroy_matmul_desc(self.desc);
        }
    }
}

unsafe fn attribute<T>(
    desc: sys::cublasLtMatmulDesc_t,
    which: sys::cublasLtMatmulDescAttributes_t,
    value: &T,
) -> Result<()> {
    // SAFETY: the caller passes the type cuBLASLt documents for `which`.
    unsafe {
        lt::set_matmul_desc_attribute(
            desc,
            which,
            (value as *const T).cast::<c_void>(),
            mem::size_of::<T>(),
        )?
    };
    Ok(())
}

pub(crate) struct Linear {
    handle: sys::cublasLtHandle_t,
    stream: Arc<CudaStream>,
    workspace: CudaSlice<u8>,
    workspace_ptr: u64,
    workspace_bytes: usize,
    plans: HashMap<(usize, usize, usize, bool), Plan>,
}

// SAFETY: the handle and the plans are host objects that cuBLASLt lets any thread use, one at a
// time; `Linear` is used through `&mut` only.
unsafe impl Send for Linear {}

impl Linear {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self> {
        rllm_cuda::ensure_toolkit_libraries()?;
        let ctx = stream.context();
        bind_context_once(ctx)?;
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let workspace_bytes = if info.compute_capability.0 >= 9 {
            32 << 20
        } else {
            4 << 20
        };
        let workspace = stream.alloc_zeros::<u8>(workspace_bytes)?;
        let workspace_ptr = workspace.device_ptr(&stream).0;
        Ok(Self {
            handle: lt::create_handle()?,
            stream,
            workspace,
            workspace_ptr,
            workspace_bytes,
            plans: HashMap::new(),
        })
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace.len()
    }

    fn plan(&mut self, m: usize, n: usize, k: usize, bias: bool) -> Result<&Plan> {
        let key = (m, n, k, bias);
        if !self.plans.contains_key(&key) {
            let bf16 = sys::cudaDataType_t::CUDA_R_16BF;
            // Row-major y[m, n] = x[m, k] w[n, k]^T is column-major y^T[n, m] = w^T x^T.
            let layouts = [
                lt::create_matrix_layout(bf16, k as u64, n as u64, k as i64)?,
                lt::create_matrix_layout(bf16, k as u64, m as u64, k as i64)?,
                lt::create_matrix_layout(bf16, n as u64, m as u64, n as i64)?,
            ];
            let desc = lt::create_matmul_desc(
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cudaDataType_t::CUDA_R_32F,
            )?;
            let mut plan = Plan {
                desc,
                layouts,
                // SAFETY: plain data, filled by the heuristic below.
                algo: unsafe { mem::zeroed() },
            };
            use sys::cublasLtMatmulDescAttributes_t as A;
            // SAFETY: every attribute gets the type cuBLASLt documents for it.
            unsafe {
                attribute(desc, A::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;
                attribute(desc, A::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;
                attribute(
                    desc,
                    A::CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                    &REFERENCE_SM_COUNT,
                )?;
                if bias {
                    attribute(
                        desc,
                        A::CUBLASLT_MATMUL_DESC_EPILOGUE,
                        &sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS,
                    )?;
                    attribute(desc, A::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bf16)?;
                }
            }
            let pref = lt::create_matmul_pref()?;
            let reduction = 2u32; // CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
            // SAFETY: a usize and a u32, as documented; the preference lives for the heuristic.
            let heuristic = unsafe {
                use sys::cublasLtMatmulPreferenceAttributes_t as P;
                let picked = lt::set_matmul_pref_attribute(
                    pref,
                    P::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&raw const self.workspace_bytes).cast::<c_void>(),
                    mem::size_of::<usize>(),
                )
                .and_then(|()| {
                    lt::set_matmul_pref_attribute(
                        pref,
                        P::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                        (&raw const reduction).cast::<c_void>(),
                        mem::size_of::<u32>(),
                    )
                })
                .and_then(|()| {
                    lt::get_matmul_algo_heuristic(
                        self.handle,
                        desc,
                        layouts[0],
                        layouts[1],
                        layouts[2],
                        layouts[2],
                        pref,
                    )
                });
                let _ = lt::destroy_matmul_pref(pref);
                picked?
            };
            plan.algo = heuristic.algo;
            self.plans.insert(key, plan);
        }
        Ok(&self.plans[&key])
    }

    /// Queues `y = x w^T (+ bias)`. All addresses are of BF16 data on this card, `x` [m, k],
    /// `w` [n, k], `bias` [n], `y` [m, n], rows packed.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        x: u64,
        w: u64,
        bias: Option<u64>,
        y: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        bind_context_once(self.stream.context())?;
        let (handle, workspace, workspace_bytes, stream) = (
            self.handle,
            self.workspace_ptr,
            self.workspace_bytes,
            self.stream.cu_stream(),
        );
        let plan = self.plan(m, n, k, bias.is_some())?;
        if let Some(bias) = bias {
            // SAFETY: a device address of n BF16 values, read when the product runs.
            unsafe {
                attribute(
                    plan.desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bias,
                )?
            };
        }
        let (alpha, beta) = (1.0f32, 0.0f32);
        // SAFETY: the caller's addresses hold the shapes above on this stream's card; the
        // workspace is this handle's own.
        unsafe {
            lt::matmul(
                handle,
                plan.desc,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                w as *const c_void,
                plan.layouts[0],
                x as *const c_void,
                plan.layouts[1],
                y as *const c_void,
                plan.layouts[2],
                y as *mut c_void,
                plan.layouts[2],
                &raw const plan.algo,
                workspace as *mut c_void,
                workspace_bytes,
                stream.cast(),
            )?;
        }
        Ok(())
    }
}

impl Drop for Linear {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        self.plans.clear();
        // SAFETY: created in `new`, destroyed once.
        let _ = unsafe { lt::destroy_handle(self.handle) };
    }
}
