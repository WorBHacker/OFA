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
    ("rmsnorm.comp", "rmsnorm", &[]),
    ("rope.comp", "rope", &[]),
    ("attn.comp", "attn", &[]),
    ("attn_softmax.comp", "attn_softmax", &[]),
    ("attn_mix_batch.comp", "attn_mix_batch", &[]),
    ("silu_mul.comp", "silu_mul", &[]),
    ("quantize.comp", "quantize", &[]),
];

/// The weight formats the model engine reads: (name in file names, define for formats.glsl).
const FORMATS: &[(&str, &str)] = &[
    ("f32", "FMT_F32"),
    ("f16", "FMT_F16"),
    ("q4_0", "FMT_Q4_0"),
    ("q5_0", "FMT_Q5_0"),
    ("q8_0", "FMT_Q8_0"),
    ("q4_k", "FMT_Q4_K"),
    ("q6_k", "FMT_Q6_K"),
];

/// Variants of gemv.comp: rows one invocation multiplies at once. Must match GEMV_ROWS in src/engine.rs.
const GEMV_ROWS: &[u32] = &[1, 2, 4];

/// Variants of gemm.comp: (tokens, rows) one invocation multiplies at once; gemm_int8.comp has
/// the same. Must match GEMM_VARIANTS in src/engine.rs.
const GEMM_VARIANTS: &[(u32, u32)] = &[(4, 1), (8, 1), (16, 1), (32, 1), (4, 2), (8, 2), (16, 2), (32, 2), (8, 4), (16, 4)];

/// The weight formats gemm_int8.comp reads: the quantized ones, whose values are small integers.
const INT8_FORMATS: &[&str] = &["q4_0", "q5_0", "q8_0", "q4_k", "q6_k"];

/// Variants of gemm_blocks.comp: (tokens per tile, rows per tile, threads, rows per subgroup,
/// tokens per subgroup). Must match BLOCK_VARIANTS and block_shape in src/engine.rs.
const BLOCK_VARIANTS: &[(u32, u32, u32, u32, u32)] =
    &[(32, 64, 64, 32, 32), (64, 64, 64, 64, 32), (32, 128, 64, 64, 32), (64, 128, 128, 64, 32)];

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

/// The commit the program is built from, for `ofa report`: a short hash, or "unknown" outside a
/// git checkout. Cargo runs this script again when HEAD or the branch it points at moves.
fn commit() -> String {
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git").args(args).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let mut watched = vec!["HEAD".to_string()];
    watched.extend(git(&["symbolic-ref", "-q", "HEAD"]));
    for name in watched {
        // a branch packed into packed-refs has no file of its own; a missing file would make
        // cargo run this script on every build
        if let Some(path) = git(&["rev-parse", "--git-path", &name]).filter(|p| Path::new(p).exists()) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into())
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rustc-env=OFA_COMMIT={}", commit());

    let compiler = find_compiler().unwrap_or_else(|| {
        panic!(
            "{} not found. Install the Vulkan SDK (https://vulkan.lunarg.com) and reopen the terminal.",
            compiler_name()
        )
    });
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shader_dir = Path::new("shaders");

    // (source file, output name, defines): the fixed list, then one variant of every
    // weight-reading shader per weight format
    let mut jobs: Vec<(String, String, Vec<String>)> = SHADERS
        .iter()
        .map(|(source, name, defines)| (source.to_string(), name.to_string(), defines.iter().map(|d| d.to_string()).collect()))
        .collect();
    for (format, define) in FORMATS {
        jobs.push(("embed.comp".into(), format!("embed_{format}"), vec![define.to_string()]));
        for rows in GEMV_ROWS {
            jobs.push(("gemv.comp".into(), format!("gemv_{format}_r{rows}"), vec![define.to_string(), format!("ROWS={rows}")]));
            jobs.push((
                "gemv.comp".into(),
                format!("gemv_{format}_r{rows}_pair"),
                vec![define.to_string(), format!("ROWS={rows}"), "PAIR".to_string()],
            ));
        }
        for (tokens, rows) in GEMM_VARIANTS {
            jobs.push((
                "gemm.comp".into(),
                format!("gemm_{format}_t{tokens}_r{rows}"),
                vec![define.to_string(), format!("TQ={}", tokens / 4), format!("RB={rows}")],
            ));
            if INT8_FORMATS.contains(format) {
                jobs.push((
                    "gemm_int8.comp".into(),
                    format!("gemi_{format}_t{tokens}_r{rows}"),
                    vec![define.to_string(), format!("T={tokens}"), format!("RB={rows}")],
                ));
            }
        }
        for (bn, bm, threads, wm, wn) in BLOCK_VARIANTS {
            assert_eq!(threads / 32, (bm / wm) * (bn / wn), "a tile's subgroups must cover it exactly");
            jobs.push((
                "gemm_blocks.comp".into(),
                format!("gemb_{format}_n{bn}_m{bm}"),
                vec![
                    define.to_string(),
                    format!("BN={bn}"),
                    format!("BM={bm}"),
                    format!("THREADS={threads}"),
                    format!("WM={wm}"),
                    format!("WN={wn}"),
                ],
            ));
        }
    }

    // attention scores of a batch: the same kernel reading the keys as a matrix of floats
    for (tokens, rows) in GEMM_VARIANTS {
        jobs.push((
            "gemm.comp".into(),
            format!("gemm_heads_t{tokens}_r{rows}"),
            vec!["FMT_F32".to_string(), "HEADS".to_string(), format!("TQ={}", tokens / 4), format!("RB={rows}")],
        ));
    }

    for (source, name, defines) in &jobs {
        let input = shader_dir.join(source);
        let output = out_dir.join(format!("{name}.spv"));
        let mut cmd = Command::new(&compiler);
        cmd.arg("-V").arg("--target-env").arg("vulkan1.3").arg("--quiet");
        for define in defines {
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
