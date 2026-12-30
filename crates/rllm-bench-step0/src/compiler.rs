//! Compile the same source for the actual devices, including non-Blackwell smoke tests.
use crate::kernels::STEP0_CUDA_SRC;
use cudarc::nvrtc::Ptx;
use rllm_cuda::compile_cuda_source;

type Error = Box<dyn std::error::Error>;

pub fn compile_for(primary: (i32, i32), peer: (i32, i32)) -> Result<(Ptx, Ptx), Error> {
    let ptx0 = compile_source(STEP0_CUDA_SRC, primary)?;
    let ptx1 = if primary == peer {
        ptx0.clone()
    } else {
        compile_source(STEP0_CUDA_SRC, peer)?
    };
    Ok((ptx0, ptx1))
}

/// Compiles one header-free CUDA C++ source for a device's compute capability.
pub fn compile_source(source: &str, cc: (i32, i32)) -> Result<Ptx, Error> {
    Ok(compile_cuda_source(source, cc)?)
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires NVRTC 12.8+ with Ada and Blackwell targets"]
    fn compile_ada_and_blackwell() {
        let (ada, blackwell) = super::compile_for((8, 9), (12, 0)).unwrap();
        for (ptx, arch) in [(ada, "sm_89"), (blackwell, "sm_120")] {
            let code = ptx.to_src();
            assert!(code.contains(arch));
            assert!(code.contains("uva_ping_master_8kb"));
            assert!(code.contains("uva_pong_worker_8kb"));
            assert!(code.contains("ld.acquire.sys.global.u32"));
            assert!(code.contains("st.release.sys.global.u32"));
            assert!(code.contains("gpu0_dequant_uva_int4"));
            assert!(
                !code.contains("st.global.u16"),
                "{arch} emitted 16-bit global stores instead of coalesced vector stores"
            );
            assert!(
                code.contains("st.global.v4.u32") || code.contains("st.global.u32"),
                "{arch} missing vectorized 32/128-bit stores"
            );
        }
    }
}
