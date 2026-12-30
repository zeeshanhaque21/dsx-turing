use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-changed=src/cpu/fitq2_core.c");
    println!("cargo:rerun-if-changed=src/cpu/fitq2_core.h");
    println!("cargo:rerun-if-changed=src/cpu/fitq2_k5.c");
    println!("cargo:rerun-if-changed=src/cpu/fitq2_k5.h");
    println!("cargo:rerun-if-changed=src/cpu/kernel6.c");
    println!("cargo:rerun-if-changed=src/cpu/kernel6.h");
    println!("cargo:rerun-if-changed=src/cpu/extractors.inc");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=DSX_KDEFS");
    println!("cargo:rerun-if-env-changed=DSX_KS");
    println!("cargo:rerun-if-env-changed=DSX_ROWT");
    println!("cargo:rerun-if-env-changed=DSX_PTXAS_V");
    println!("cargo:rerun-if-env-changed=LUMEN_ALLOW_LOCAL_COMPILE");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("dsx.fatbin");
    let out_nofma = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("dsx_nofma.fatbin");
    let out_fitq2 = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("fitq2.fatbin");
    let out_muse = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("muse.fatbin");
    let nofma = env::var_os("CARGO_FEATURE_NOFMA").is_some();

    // FITQ 2.0.1 AVX2 CPU kernels (fitq2_k5.c / fitq2_core.c): link only on
    // x86_64 hosts with a C compiler. ARM hosts (the Mac) get the scalar
    // fallback in cpu/fitq2_k5.rs; the feature flag gates the FFI.
    build_fitq2_cpu();

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        std::fs::write(&out, []).unwrap();
        std::fs::write(&out_nofma, []).unwrap();
        std::fs::write(&out_fitq2, []).unwrap();
        std::fs::write(&out_muse, []).unwrap();
        return;
    }
    // Local-compile stub: NVCC=/usr/bin/true with LUMEN_ALLOW_LOCAL_COMPILE=1
    // (the Mac gate) must produce empty fatbins so `cargo check --features
    // cuda` passes without a CUDA toolkit. A real nvcc is required otherwise.
    let stub = env::var_os("NVCC").is_some_and(|v| v == "/usr/bin/true")
        && env::var_os("LUMEN_ALLOW_LOCAL_COMPILE").is_some_and(|v| v == "1");
    if stub {
        std::fs::write(&out, []).unwrap();
        std::fs::write(&out_nofma, []).unwrap();
        std::fs::write(&out_fitq2, []).unwrap();
        std::fs::write(&out_muse, []).unwrap();
        println!("cargo:warning=NVCC stub (/usr/bin/true): empty fatbins, cuda check only");
        return;
    }
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if let Ok(cp) = env::var("CUDA_PATH") {
            let p = PathBuf::from(cp).join("bin/nvcc");
            if p.exists() {
                return p.to_string_lossy().into_owned();
            }
        }
        for p in [
            "/usr/local/cuda-13.5/bin/nvcc",
            "/usr/local/cuda-13/bin/nvcc",
            "/opt/cuda/bin/nvcc",
            "/usr/local/cuda/bin/nvcc",
        ] {
            if std::path::Path::new(p).exists() {
                return p.to_string();
            }
        }
        "nvcc".to_string()
    });
    // 75 = RTX 2080 Ti (Turing); 86 = RTX 3090; 120 = RTX 5090
    let archs = env::var("CUDA_ARCHS").unwrap_or_else(|_| "75,86,120".into());
    let arch_list: Vec<&str> = archs.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    let mut cmd = Command::new(&nvcc);
    cmd.args(["--fatbin", "-std=c++17", "-O3", "--prec-div=true", "--prec-sqrt=true", "-lineinfo"]);
    if env::var("DSX_PTXAS_V").is_ok_and(|v| v == "1") {
        cmd.arg("-Xptxas=-v");
    }
    for &a in &arch_list {
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    if let Some(&lowest) = arch_list.iter().min_by_key(|a| a.parse::<u32>().unwrap_or(u32::MAX)) {
        cmd.arg(format!("-gencode=arch=compute_{lowest},code=compute_{lowest}"));
    }
    // DSX_KDEFS="-DABL=5": extra nvcc defines for experiments (expert_fast.cuh ABL ablations); never for real runs
    if let Ok(r) = env::var("DSX_ROWT") {
        cmd.arg(format!("-DROWT={r}"));
    }
    if let Ok(k) = env::var("DSX_KS") {
        cmd.arg(format!("-DKS={k}"));
    }
    if let Ok(d) = env::var("DSX_KDEFS") {
        cmd.args(d.split_whitespace());
    }
    let mut cmd2 = Command::new(&nvcc);
    cmd2.args(cmd.get_args()).arg("--fmad=false");
    cmd.args(["src/kernels/dsx.cu", "-o"]).arg(&out);
    let st = cmd.status().expect("nvcc is required for the cuda feature");
    assert!(st.success(), "kernel compilation failed");
    if !nofma {
        std::fs::write(&out_nofma, []).unwrap();
    } else {
        cmd2.args(["src/kernels/dsx.cu", "-o"]).arg(&out_nofma);
        let st = cmd2.status().expect("nvcc is required for the cuda feature");
        assert!(st.success(), "kernel compilation (no FMA) failed");
    }
    // FITQ 2.0.1 kernels: separate fatbin, sm_75 only (the x4 / M=1 x2 /
    // M=4 kernels target Turing mma m8n8k16 + __dp4a).
    let fitq2_archs = env::var("FITQ2_CUDA_ARCHS").unwrap_or_else(|_| "75".into());
    let mut fcmd = Command::new(&nvcc);
    fcmd.args(["--fatbin", "-std=c++17", "-O3", "--prec-div=true", "--prec-sqrt=true", "-lineinfo"]);
    if env::var("DSX_PTXAS_V").is_ok_and(|v| v == "1") {
        fcmd.arg("-Xptxas=-v");
    }
    for a in fitq2_archs.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        fcmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    fcmd.args(["src/kernels/fitq2.cu", "-o"]).arg(&out_fitq2);
    let st = fcmd.status().expect("nvcc is required for the cuda feature");
    assert!(st.success(), "FITQ 2.0.1 kernel compilation failed");

    // Muse-Glimmer text-tower helper kernels (attention / RoPE / lm_head /
    // elementwise) compiled with the same arch list.
    let mut mcmd = Command::new(&nvcc);
    mcmd.args(["--fatbin", "-std=c++17", "-O3", "--prec-div=true", "--prec-sqrt=true"]);
    for a in fitq2_archs.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        mcmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    mcmd.args(["src/kernels/muse.cu", "-o"]).arg(&out_muse);
    let st = mcmd.status().expect("nvcc is required for the cuda feature");
    assert!(st.success(), "Muse kernel compilation failed");
}

fn build_fitq2_cpu() {
    if env::consts::ARCH != "x86_64" {
        return;
    }
    // Only attempt the C build when a C compiler is discoverable; otherwise
    // leave the scalar fallback in place (feature off).
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    if Command::new(&cc).arg("--version").output().is_err() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut cmd = Command::new(&cc);
    cmd.args([
        "-O3",
        "-mavx2",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-I",
        "src/cpu",
        "-c",
        "src/cpu/fitq2_core.c",
        "-o",
    ])
    .arg(out.join("fitq2_core.o"));
    let st = cmd.status().expect("cc is required for the FITQ 2.0.1 CPU kernels");
    assert!(st.success(), "fitq2_core.c compilation failed");
    let mut cmd = Command::new(&cc);
    cmd.args([
        "-O3",
        "-mavx2",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-I",
        "src/cpu",
        "-c",
        "src/cpu/fitq2_k5.c",
        "-o",
    ])
    .arg(out.join("fitq2_k5.o"));
    let st = cmd.status().expect("cc is required for the FITQ 2.0.1 CPU kernels");
    assert!(st.success(), "fitq2_k5.c compilation failed");
    // Phase-5 kernel6 (all 10 expert codes incl. fq3/fq3p5/fq2p5). Renaming
    // its repack/decode/quantize symbols keeps them disjoint from fitq2_k5.c;
    // matvec_k6_range is unique. It shares fitq2_core.c (fq2_by_name etc.).
    let mut cmd = Command::new(&cc);
    cmd.args([
        "-O3",
        "-mavx2",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-I",
        "src/cpu",
        "-Drepack_tiles=fitq2_k6_repack_tiles",
        "-Ddecode_tile_repacked=fitq2_k6_decode_tile_repacked",
        "-Dquantize_a7_block128_sums=fitq2_k6_quantize_a7_block128_sums",
        "-c",
        "src/cpu/kernel6.c",
        "-o",
    ])
    .arg(out.join("fitq2_k6.o"));
    let st = cmd.status().expect("cc is required for the FITQ 2.0.1 CPU kernels");
    assert!(st.success(), "kernel6.c compilation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    // Link all objects via a static archive built with `ar` when available,
    // falling back to direct object emission through cargo:rustc-link-arg.
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let archive = out.join("libfitq2_k5.a");
    let mut cmd = Command::new(&ar);
    cmd.args(["rcs"]).arg(&archive).arg(out.join("fitq2_core.o")).arg(out.join("fitq2_k5.o")).arg(out.join("fitq2_k6.o"));
    if cmd.status().is_ok_and(|s| s.success()) {
        println!("cargo:rustc-link-lib=static=fitq2_k5");
        println!("cargo:rustc-cfg=fitq2_cpu");
        println!("cargo:rustc-cfg=fitq2_k6");
        return;
    }
    // No ar: emit link args for the objects directly.
    println!("cargo:rustc-link-arg={}", out.join("fitq2_core.o").display());
    println!("cargo:rustc-link-arg={}", out.join("fitq2_k5.o").display());
    println!("cargo:rustc-link-arg={}", out.join("fitq2_k6.o").display());
    println!("cargo:warning=fitq2 CPU kernels linked as objects (no ar)");
    println!("cargo:rustc-cfg=fitq2_cpu");
    println!("cargo:rustc-cfg=fitq2_k6");
}
