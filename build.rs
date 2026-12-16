//! Compiles the compute shaders in `shaders/` to SPIR-V with glslangValidator from the Vulkan SDK.
//! One source can give several binaries: the variant table below passes different `-D` defines.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// (source file, output name without extension, preprocessor defines)
const SHADERS: &[(&str, &str, &[&str])] = &[
    ("gemm_base.comp", "gemm_base_f16", &["STORE_F16"]),
    ("gemm_base.comp", "gemm_base_f32", &[]),
    ("gemm_dot.comp", "gemm_dot_i8", &[]),
    ("gemm_coop.comp", "gemm_coop_f32_t1", &["ACC_F32", "TM=1", "TN=1"]),
    ("gemm_coop.comp", "gemm_coop_f32_t2", &["ACC_F32", "TM=2", "TN=2"]),
    ("gemm_coop.comp", "gemm_coop_f32_t4", &["ACC_F32", "TM=4", "TN=4"]),
    ("gemm_coop.comp", "gemm_coop_f16_t1", &["TM=1", "TN=1"]),
    ("gemm_coop.comp", "gemm_coop_f16_t2", &["TM=2", "TN=2"]),
    ("gemm_coop.comp", "gemm_coop_f16_t4", &["TM=4", "TN=4"]),
    // the model engine: one variant of the weight-reading shaders per weight format
    ("embed.comp", "embed_f32", &["FMT_F32"]),
    ("embed.comp", "embed_f16", &["FMT_F16"]),
    ("embed.comp", "embed_q4_0", &["FMT_Q4_0"]),
    ("embed.comp", "embed_q5_0", &["FMT_Q5_0"]),
    ("embed.comp", "embed_q8_0", &["FMT_Q8_0"]),
    ("embed.comp", "embed_q4_k", &["FMT_Q4_K"]),
    ("embed.comp", "embed_q6_k", &["FMT_Q6_K"]),
    ("gemv.comp", "gemv_f32", &["FMT_F32"]),
    ("gemv.comp", "gemv_f16", &["FMT_F16"]),
    ("gemv.comp", "gemv_q4_0", &["FMT_Q4_0"]),
    ("gemv.comp", "gemv_q5_0", &["FMT_Q5_0"]),
    ("gemv.comp", "gemv_q8_0", &["FMT_Q8_0"]),
    ("gemv.comp", "gemv_q4_k", &["FMT_Q4_K"]),
    ("gemv.comp", "gemv_q6_k", &["FMT_Q6_K"]),
    ("rmsnorm.comp", "rmsnorm", &[]),
    ("rope.comp", "rope", &[]),
    ("attn_scores.comp", "attn_scores", &[]),
    ("attn_mix.comp", "attn_mix", &[]),
    ("silu_mul.comp", "silu_mul", &[]),
];

fn compiler_name() -> &'static str {
    if cfg!(windows) { "glslangValidator.exe" } else { "glslangValidator" }
}

fn find_compiler() -> Option<PathBuf> {
    let exe = compiler_name();
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        for dir in ["Bin", "bin"] {
            let candidate = Path::new(&sdk).join(dir).join(exe);
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    // A shell opened before the SDK was installed does not see VULKAN_SDK yet: look in the default place.
    if cfg!(windows) {
        if let Ok(entries) = std::fs::read_dir("C:\\VulkanSDK") {
            let mut versions: Vec<PathBuf> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            versions.sort();
            for version in versions.iter().rev() {
                let candidate = version.join("Bin").join(exe);
                if candidate.exists() {
                    return Some(candidate);
                }
            }
        }
    }
    // Last resort: whatever is on PATH.
    Command::new(exe).arg("--version").output().ok().map(|_| PathBuf::from(exe))
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let compiler = find_compiler().unwrap_or_else(|| {
        panic!(
            "{} not found. Install the Vulkan SDK (https://vulkan.lunarg.com) and reopen the terminal.",
            compiler_name()
        )
    });
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shader_dir = Path::new("shaders");

    for (source, name, defines) in SHADERS {
        let input = shader_dir.join(source);
        let output = out_dir.join(format!("{name}.spv"));
        let mut cmd = Command::new(&compiler);
        cmd.arg("-V").arg("--target-env").arg("vulkan1.3").arg("--quiet");
        for define in *defines {
            cmd.arg(format!("-D{define}"));
        }
        cmd.arg("-o").arg(&output).arg(&input);
        let result = cmd.output().unwrap_or_else(|e| panic!("cannot run {}: {e}", compiler.display()));
        if !result.status.success() {
            panic!(
                "shader {source} ({name}) failed to compile:\n{}{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
}
