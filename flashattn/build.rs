// Build script for candle-flash-attn 0.11.1, trimmed for bouquins.
//
// Upstream compiles 53 CUDA files: every head dimension (32 to 512), fp16
// and bf16, causal or not, plus split-KV variants. That takes about 17
// minutes and puts some 240 MB of GPU code in the binary. bouquins' encoder
// (XLM-RoBERTa base: 12 heads of dimension 64, fp16, bidirectional) needs
// one of them.
//
// The sources in upstream/ are the released crate, unmodified. This script
// copies the kernels to OUT_DIR, replaces run_mha_fwd in flash_api.cu with
// a dispatch to the one compiled kernel, and builds the library with the
// same nvcc flags and CUTLASS commit as upstream's build.rs. If upstream's
// run_mha_fwd differs from the text below (after a candle upgrade), the
// build stops instead of guessing.
use anyhow::{bail, Context, Result};
use cudaforge::KernelBuilder;
use std::{fs, path::Path, path::PathBuf};

/// Same CUTLASS commit as upstream/build.rs.
const CUTLASS_COMMIT: &str = "7d49e6c7e2f8896c47f586706e67e1fb215529dc";

/// Kernels to compile, besides flash_api.cu. Must match DISPATCH below.
const KERNELS: &[&str] = &["flash_fwd_hdim64_fp16_sm80.cu"];

/// run_mha_fwd as released in candle-flash-attn 0.11.1 (kernels/flash_api.cu).
const UPSTREAM_DISPATCH: &str = r#"void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
  FP16_SWITCH(!params.is_bf16, [&] {
      BOOL_SWITCH(params.is_causal, Is_causal, [&] {
          if (params.block_table != nullptr) {
              // Only the splitkv kernel understands paged KV; head dims here match the host-side gate.
              if (params.d <= 64) {
                  run_mha_fwd_splitkv_paged_<elem_type, 64, Is_causal>(params, stream);
              } else if (params.d <= 128) {
                  run_mha_fwd_splitkv_paged_<elem_type, 128, Is_causal>(params, stream);
              } else if (params.d <= 256) {
                  run_mha_fwd_splitkv_paged_<elem_type, 256, Is_causal>(params, stream);
              } else {
                  run_mha_fwd_splitkv_paged_<elem_type, 512, Is_causal>(params, stream);
              }
          } else {
              HEADDIM_SWITCH(params.d, [&] {
                  run_mha_fwd_<elem_type, kHeadDim, Is_causal>(params, stream);
              });
          }
      });
  });
}
"#;

/// Replacement: only fp16, head dimensions 33 to 64, non-causal, no paged
/// KV cache. Anything else aborts with a message rather than calling a
/// kernel that was not compiled (it would fail to link).
const DISPATCH: &str = r#"void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
  // bouquins: only flash_fwd_hdim64_fp16_sm80.cu is compiled (see build.rs).
  if (params.is_bf16 || params.is_causal || params.block_table != nullptr
      || params.d <= 32 || params.d > 64) {
      fprintf(stderr,
              "candle-flash-attn (bouquins build): unsupported configuration: "
              "bf16=%d causal=%d paged=%d head_dim=%d; only fp16, non-causal, "
              "head dimension 64 is compiled\n",
              (int)params.is_bf16, (int)params.is_causal,
              (int)(params.block_table != nullptr), (int)params.d);
      abort();
  }
  run_mha_fwd_<cutlass::half_t, 64, false>(params, stream);
}
"#;

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let dest = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &dest)?;
        } else {
            fs::copy(entry.path(), &dest)?;
        }
    }
    Ok(())
}

/// FNV-1a over the header files, passed to nvcc as upstream does so that a
/// header change produces a different library.
fn header_hash(dir: &Path) -> Result<u64> {
    let mut names: Vec<_> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.ends_with(".h") || n.ends_with(".cuh"))
        .collect();
    names.sort();
    let mut hash: u64 = 14695981039346656037;
    for name in names {
        for &b in name.as_bytes().iter().chain(fs::read(dir.join(&name))?.iter()) {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(1099511628211);
        }
    }
    Ok(hash)
}

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=upstream/kernels");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").context("OUT_DIR not set")?);
    let build_dir = match std::env::var("CANDLE_FLASH_ATTN_BUILD_DIR") {
        Ok(dir) => PathBuf::from(dir)
            .canonicalize()
            .context("CANDLE_FLASH_ATTN_BUILD_DIR does not exist")?,
        Err(_) => out_dir.clone(),
    };

    // Work on a copy so that upstream/ stays as released.
    let kernels = out_dir.join("kernels");
    if kernels.exists() {
        fs::remove_dir_all(&kernels)?;
    }
    copy_dir(Path::new("upstream/kernels"), &kernels)?;

    let api = kernels.join("flash_api.cu");
    let source = fs::read_to_string(&api)?;
    let matches = source.matches(UPSTREAM_DISPATCH).count();
    if matches != 1 {
        bail!(
            "upstream/kernels/flash_api.cu: run_mha_fwd found {matches} times, expected once. \
             candle-flash-attn changed: update UPSTREAM_DISPATCH, DISPATCH and KERNELS in build.rs"
        );
    }
    let patched = format!(
        "#include <cstdio>\n#include <cstdlib>\n{}",
        source.replacen(UPSTREAM_DISPATCH, DISPATCH, 1)
    );
    fs::write(&api, patched)?;

    let mut sources = vec![api];
    for k in KERNELS {
        let path = kernels.join(k);
        if !path.exists() {
            bail!("upstream/kernels/{k} not found: update KERNELS in build.rs");
        }
        sources.push(path);
    }

    let hash_arg = format!("-DCANDLE_FLASH_ATTN_HEADER_HASH=0x{:016x}", header_hash(&kernels)?);
    let mut builder = KernelBuilder::new()
        .source_files(&sources)
        .out_dir(&build_dir)
        .with_cutlass(Some(CUTLASS_COMMIT))
        .arg("-std=c++17")
        .arg("-O3")
        .arg("-U__CUDA_NO_HALF_OPERATORS__")
        .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
        .arg("-U__CUDA_NO_HALF2_OPERATORS__")
        .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
        .arg("--expt-relaxed-constexpr")
        .arg("--expt-extended-lambda")
        .arg("--use_fast_math")
        .arg("--verbose")
        .arg(&hash_arg)
        .thread_percentage(0.5);

    let msvc = std::env::var("TARGET").is_ok_and(|t| t.contains("msvc"));
    if msvc {
        builder = builder.arg("-D_USE_MATH_DEFINES");
    } else {
        builder = builder.arg("-Xcompiler").arg("-fPIC");
    }

    builder
        .build_lib(build_dir.join("libflashattention.a"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    println!("cargo::rustc-link-search={}", build_dir.display());
    println!("cargo::rustc-link-lib=flashattention");
    println!("cargo::rustc-link-lib=dylib=cudart");
    if !msvc {
        println!("cargo::rustc-link-lib=dylib=stdc++");
    }
    Ok(())
}
