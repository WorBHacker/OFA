//! `ofa report`: what a first run on a new card should tell, in one text file to send back.
//!
//! The steps are this program's own commands, each run as a process of its own: a driver that
//! crashes or hangs in one of them takes only that step down, and the file keeps everything
//! before it. A step writes straight into the file as it goes. The file names the model by its
//! file name only, since a full path may carry the name of the computer's user.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::gpu::Res;

/// The text whose prompt and answer speed the report measures: about 520 tokens with the
/// Qwen2.5 tokenizer, wrapped as a chat message.
const LONG_PROMPT: &str = include_str!("report_prompt.txt");
/// The text of the comparisons with the processor, which reads a prompt one token at a time
/// and slowly: short, so that a 7B model on an older processor still takes minutes, not hours,
/// yet with the chat wrapping past TUNE_QUICK_TOKENS (64), below which the engine keeps to
/// the exact kernel and the kernels that round would go unchecked.
const SHORT_PROMPT: &str = "A graphics card that runs a language model reads the prompt many words at a time, which is \
                            limited by arithmetic, and writes the answer one word at a time, reading every weight for \
                            each word. Explain in two sentences which of these two jobs an older card does well.";

/// A step still running after this long is stopped: a driver may hang instead of crashing.
const STEP_LIMIT: Duration = Duration::from_secs(30 * 60);

pub struct ReportOptions {
    pub model: Option<PathBuf>,
    pub device: Option<usize>,
}

struct Step {
    title: &'static str,
    /// what the reader of the report should expect of it
    expect: &'static str,
    args: Vec<String>,
    /// the command as the report shows it
    shown: String,
}

fn steps(opts: &ReportOptions) -> Vec<Step> {
    let device: Vec<String> = opts.device.map(|d| vec!["--device".into(), d.to_string()]).unwrap_or_default();
    let device_shown = opts.device.map(|d| format!(" --device {d}")).unwrap_or_default();
    let step = |title, expect, args: &[&str], shown: &str| Step {
        title,
        expect,
        args: args.iter().map(|a| a.to_string()).chain(device.iter().cloned()).collect(),
        shown: format!("ofa {shown}{device_shown}"),
    };
    let mut steps = vec![
        Step {
            title: "devices",
            expect: "What every Vulkan device on this computer reports, and the kernel tier OFA gives it.",
            args: vec!["probe".into()],
            shown: "ofa probe".into(),
        },
        step(
            "weight formats",
            "Every weight-reading shader against the processor, format by format. Every line should end in ok.",
            &["check"],
            "check",
        ),
    ];
    if let Some(model) = &opts.model {
        let model = model.to_string_lossy();
        let name = Path::new(&*model).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let short = format!("run {name} --prompt \"{SHORT_PROMPT}\" --max-tokens 8 --verify");
        steps.push(step(
            "whole model, exact",
            "The model in 32-bit floats against the processor, which goes one token at a time. \
             They should agree: score differences near 0 and no step with a different token.",
            &["run", &model, "--prompt", SHORT_PROMPT, "--max-tokens", "8", "--verify", "--exact"],
            &format!("{short} --exact"),
        ));
        steps.push(step(
            "whole model, fast kernels",
            "The same with the kernels that round on the way in (matrix blocks to 16-bit floats, \
             the 8-bit kernel to 8-bit integers). Scores move by up to about half a point; where \
             two tokens were nearly even, the pick may change, and the run then ends with an error.",
            &["run", &model, "--prompt", SHORT_PROMPT, "--max-tokens", "8", "--verify"],
            &short,
        ));
        let long = format!("run {name} --prompt <a text of about 520 tokens> --max-tokens 64");
        steps.push(step(
            "speed",
            "Prompt and answer speed with the quick choice of batch kernels, then where the time goes.",
            &["run", &model, "--prompt", LONG_PROMPT, "--max-tokens", "64", "--profile"],
            &format!("{long} --profile"),
        ));
        steps.push(step(
            "speed, thorough kernel search",
            "The same after trying every batch kernel on this card, and which ones won.",
            &["run", &model, "--prompt", LONG_PROMPT, "--max-tokens", "64", "--tune"],
            &format!("{long} --tune"),
        ));
    }
    steps.push(step(
        "multiply kernels",
        "The raw matrix multiply kernels of every tier the card has, timed and checked.",
        &["bench"],
        "bench",
    ));
    steps
}

pub fn run(opts: &ReportOptions) -> Res<()> {
    if let Some(model) = opts.model.as_ref().filter(|m| !m.is_file()) {
        return Err(format!("no model file at {}", model.display()));
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this program's own file: {e}"))?;
    let (date, time) = utc_now();
    let path = PathBuf::from(format!("ofa-report-{date}-{}.txt", time.replace(':', "")));
    let mut file = File::create(&path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    let write_err = |e: std::io::Error| format!("cannot write {}: {e}", path.display());

    let mut head = String::new();
    head += "OFA report\n";
    head += &format!("program  : ofa {}, commit {}\n", env!("CARGO_PKG_VERSION"), env!("OFA_COMMIT"));
    head += &format!("made     : {date} {time} UTC\n");
    head += &format!("system   : {}\n", system_name());
    if let Some(cpu) = processor_name() {
        head += &format!("processor: {cpu}\n");
    }
    if let Some((total, free)) = system_memory() {
        head += &format!("memory   : {} in all, {} free\n", crate::probe::gb(total), crate::probe::gb(free));
    }
    match &opts.model {
        Some(model) => {
            let name = model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let size = std::fs::metadata(model).map(|m| crate::probe::gb(m.len())).unwrap_or_default();
            head += &format!("model    : {name}, {size}\n");
        }
        None => head += "model    : none given, so the whole-model and speed steps are left out\n",
    }
    write!(file, "{head}").map_err(write_err)?;
    print!("{head}");

    let steps = steps(opts);
    for (i, step) in steps.iter().enumerate() {
        print!("\n[{}/{}] {} ... ", i + 1, steps.len(), step.title);
        let _ = std::io::stdout().flush();
        let banner = format!("\n==== {}/{} {}\n{}\n$ {}\n\n", i + 1, steps.len(), step.title, step.expect, step.shown);
        write!(file, "{banner}").map_err(write_err)?;
        let outcome = run_step(&exe, &step.args, &file);
        writeln!(file, "\n---- {outcome}").map_err(write_err)?;
        print!("{outcome}");
    }
    println!("\n\nThe report is in {}", path.display());
    Ok(())
}

/// Runs one step with its output going into `file`, and says how it ended.
fn run_step(exe: &Path, args: &[String], file: &File) -> String {
    let handles = file.try_clone().and_then(|out| Ok((out, file.try_clone()?)));
    let (out, err) = match handles {
        Ok(handles) => handles,
        Err(e) => return format!("not run: cannot hand the report file to it: {e}"),
    };
    let started = Instant::now();
    let mut child = match Command::new(exe).args(args).stdin(Stdio::null()).stdout(out).stderr(err).spawn() {
        Ok(child) => child,
        Err(e) => return format!("not run: {e}"),
    };
    loop {
        let seconds = started.elapsed().as_secs_f64();
        match child.try_wait() {
            Ok(Some(status)) => {
                return match status.code() {
                    Some(0) => format!("ok, {seconds:.1} s"),
                    // on Windows a crash ends a process with a code such as 0xC0000005
                    Some(code) => format!("ended with code {code} (0x{:08X}) after {seconds:.1} s", code as u32),
                    None => format!("ended without a code after {seconds:.1} s"),
                };
            }
            Ok(None) if started.elapsed() > STEP_LIMIT => {
                let _ = child.kill();
                let _ = child.wait();
                return format!("stopped after {} minutes without an end", STEP_LIMIT.as_secs() / 60);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return format!("lost track of it after {seconds:.1} s: {e}"),
        }
    }
}

/// Today's date and the time of day in UTC, as 2026-12-22 and 14:05.
fn utc_now() -> (String, String) {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    utc_from_unix(secs)
}

fn utc_from_unix(secs: u64) -> (String, String) {
    let (days, rest) = ((secs / 86_400) as i64, secs % 86_400);
    // days since 1970-01-01 to a civil date (the algorithm of Howard Hinnant's date library)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (format!("{year:04}-{month:02}-{day:02}"), format!("{:02}:{:02}", rest / 3600, rest % 3600 / 60))
}

/// The operating system and its version, as its own command prints them.
fn system_name() -> String {
    let (program, args): (&str, &[&str]) = if cfg!(windows) { ("cmd", &["/C", "ver"]) } else { ("uname", &["-srm"]) };
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| std::env::consts::OS.to_string())
}

/// The processor's name, as Windows keeps it.
fn processor_name() -> Option<String> {
    if !cfg!(windows) {
        return None;
    }
    let out = Command::new("reg")
        .args(["query", r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "/v", "ProcessorNameString"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = text.lines().find(|l| l.contains("ProcessorNameString"))?;
    Some(line.split("REG_SZ").nth(1)?.trim().to_string())
}

/// The computer's memory: all of it and what is free now.
#[cfg(windows)]
fn system_memory() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some((status.total_phys, status.avail_phys))
}

#[cfg(not(windows))]
fn system_memory() -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_come_out_right() {
        assert_eq!(utc_from_unix(0), ("1970-01-01".into(), "00:00".into()));
        assert_eq!(utc_from_unix(1_700_000_000), ("2023-11-14".into(), "22:13".into()));
        // a leap day, and the last minute of a year
        assert_eq!(utc_from_unix(1_709_164_800), ("2024-02-29".into(), "00:00".into()));
        assert_eq!(utc_from_unix(1_798_761_599), ("2026-12-31".into(), "23:59".into()));
    }
}
