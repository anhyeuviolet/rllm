//! Shared CUDA Toolkit library preloading and header-free NVRTC compilation.

use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};

use crate::device::CudaError;

#[cfg(windows)]
static TOOLKIT_DLLS: std::sync::OnceLock<Vec<libloading::os::windows::Library>> =
    std::sync::OnceLock::new();

#[cfg(windows)]
fn load_windows_toolkit_dlls() -> Result<Vec<libloading::os::windows::Library>, CudaError> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
    };
    use std::path::PathBuf;

    let Some(root) = std::env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    else {
        return Ok(Vec::new());
    };
    let version = cudarc::driver::sys::CUDA_VERSION;
    let major = version / 1000;
    let minor = (version % 1000) / 10;
    let builtins = format!("nvrtc-builtins64_{major}{minor}.dll");

    for dir in [root.join("bin/x64"), root.join("bin")] {
        let Some(nvrtc) = cudarc::get_lib_name_candidates("nvrtc")
            .iter()
            .map(|name| dir.join(name))
            .find(|p| p.is_file())
        else {
            continue;
        };
        let mut candidates = vec![nvrtc, dir.join(&builtins)];
        for lib_name in ["cublas", "cublasLt"] {
            if let Some(found) = cudarc::get_lib_name_candidates(lib_name)
                .iter()
                .map(|name| dir.join(name))
                .find(|p| p.is_file())
            {
                candidates.push(found);
            }
        }
        let mut loaded = Vec::new();
        for path in candidates {
            if path.is_file() {
                // SAFETY: absolute DLL paths inside the selected CUDA toolkit.
                let lib = unsafe {
                    Library::load_with_flags(
                        &path,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                    )
                }
                .map_err(|err| {
                    CudaError::Toolkit(format!("Cannot load {}: {err}", path.display()))
                })?;
                loaded.push(lib);
            }
        }
        return Ok(loaded);
    }
    Ok(Vec::new())
}

/// Ensures CUDA Toolkit DLLs (`nvrtc`, `nvrtc-builtins`, `cublas`, `cublasLt`) under
/// `CUDA_PATH` are preloaded once on Windows without mutating `PATH`.
pub fn ensure_toolkit_libraries() -> Result<(), CudaError> {
    #[cfg(windows)]
    {
        if TOOLKIT_DLLS.get().is_none() {
            let libs = load_windows_toolkit_dlls()?;
            let _ = TOOLKIT_DLLS.set(libs);
        }
    }
    Ok(())
}

/// Compiles one header-free CUDA C++ source for `(major, minor)` compute capability via NVRTC.
pub fn compile_cuda_source(source: &str, (major, minor): (i32, i32)) -> Result<Ptx, CudaError> {
    ensure_toolkit_libraries()?;
    // SAFETY: probe the NVRTC shared library before cudarc's lazy loader panics.
    if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
        return Err(CudaError::Toolkit(format!(
            "NVRTC not found; this build looks for that of CUDA {}. Check CUDA_PATH on Windows, where it has to be that very version, or LD_LIBRARY_PATH on Linux.",
            cudarc::driver::sys::CUDA_VERSION
        )));
    }
    let arch = format!("compute_{major}{minor}");
    let options = CompileOptions {
        options: vec![format!("--gpu-architecture={arch}")],
        ..Default::default()
    };
    Ok(compile_ptx_with_opts(source, options)?)
}
