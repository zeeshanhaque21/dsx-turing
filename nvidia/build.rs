use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=DSX_KDEFS");
    println!("cargo:rerun-if-env-changed=DSX_KS");
    println!("cargo:rerun-if-env-changed=DSX_ROWT");
    println!("cargo:rerun-if-env-changed=DSX_PTXAS_V");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("dsx.fatbin");
    // the same kernels without fused multiply-add: some GPUs (the CMP 170HX, a GA100) throttle FFMA but not FMUL/FADD
    let out_nofma = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("dsx_nofma.fatbin");
    // the second image (no FMA) only with the `nofma` feature: it doubles the nvcc time and is used only with DSX_NOFMA
    let nofma = env::var_os("CARGO_FEATURE_NOFMA").is_some();
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        std::fs::write(&out, []).unwrap();
        std::fs::write(&out_nofma, []).unwrap();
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
    let mut cmd = Command::new(nvcc);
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
    let mut cmd2 = Command::new(cmd.get_program());
    cmd2.args(cmd.get_args()).arg("--fmad=false");
    cmd.args(["src/kernels/dsx.cu", "-o"]).arg(&out);
    let st = cmd.status().expect("nvcc is required for the cuda feature");
    assert!(st.success(), "kernel compilation failed");
    if !nofma {
        std::fs::write(&out_nofma, []).unwrap();
        return;
    }
    cmd2.args(["src/kernels/dsx.cu", "-o"]).arg(&out_nofma);
    let st = cmd2.status().expect("nvcc is required for the cuda feature");
    assert!(st.success(), "kernel compilation (no FMA) failed");
}
