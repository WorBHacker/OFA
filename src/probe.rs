//! `ofa probe`: what each Vulkan device on this machine can do and how much memory it has for models.

use crate::gpu::{self, CoopCfg, DeviceInfo, Gpu, Res, Tier};
use ash::vk;

pub fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / (1u64 << 30) as f64)
}

fn yes(flag: bool) -> &'static str {
    if flag { "yes" } else { "no" }
}

pub fn coop_line(c: &CoopCfg) -> String {
    format!(
        "{}x{}x{}  {} * {} + {} -> {}",
        c.m,
        c.n,
        c.k,
        gpu::component_name(c.a),
        gpu::component_name(c.b),
        gpu::component_name(c.c),
        gpu::component_name(c.result)
    )
}

pub fn tier_line(info: &DeviceInfo) -> String {
    match info.tier() {
        Tier::Matrix => {
            let cfg = info.coop_f16().expect("matrix tier always has a configuration");
            format!("MATRIX  (matrix blocks, {})", coop_line(&cfg))
        }
        Tier::Dot => "DOT  (hardware 8-bit dot product, no matrix blocks)".into(),
        Tier::Base => "BASE  (plain float arithmetic)".into(),
        Tier::Unsupported => "UNSUPPORTED  (needs Vulkan 1.3 and a compute queue)".into(),
    }
}

fn print_device(index: usize, d: &DeviceInfo) {
    println!("[{index}] {}  ({}, {})", d.name, d.vendor(), d.kind());
    println!("    driver      : {} {}, Vulkan {}", d.driver_name, d.driver_info, gpu::version_string(d.api_version));
    println!("    kernel tier : {}", tier_line(d));

    for (i, heap) in d.heaps.iter().enumerate() {
        let place = if heap.device_local { "on the device" } else { "system RAM" };
        match (heap.budget, heap.usage) {
            (Some(budget), Some(usage)) => println!(
                "    memory {i}    : {} {place}; this process may use {}, uses {}",
                gb(heap.size),
                gb(budget),
                gb(usage)
            ),
            _ => println!("    memory {i}    : {} {place}; the driver reports no budget", gb(heap.size)),
        }
    }
    match d.free_device_memory() {
        Some(free) => println!("    for models  : {} free on the device right now", gb(free)),
        None => println!("    for models  : unknown, the driver reports no budget"),
    }

    if !d.usable() {
        println!();
        return;
    }
    let f = &d.feat;
    println!(
        "    subgroup    : {} lanes (min {}, max {}); can be held to {}: {}",
        d.subgroup_size,
        d.min_subgroup_size,
        d.max_subgroup_size,
        gpu::MATRIX_SUBGROUP,
        yes(d.runs_subgroups_of(gpu::MATRIX_SUBGROUP))
    );
    println!(
        "    types       : f16 math {} | f16 storage {} | i8 math {} | i8 storage {}",
        yes(f.float16),
        yes(f.storage16),
        yes(f.int8),
        yes(f.storage8)
    );
    println!(
        "    8-bit dot   : supported {} | done in hardware: signed x signed {}, signed x unsigned {}",
        yes(f.int_dot),
        yes(d.dot_accelerated),
        yes(d.dot_mixed_accelerated)
    );
    if f.coop {
        let subgroup: Vec<&CoopCfg> = d.coop.iter().filter(|c| c.scope == vk::ScopeKHR::SUBGROUP).collect();
        println!(
            "    matrix      : {} configurations, {} at subgroup scope, usable in compute {}",
            d.coop.len(),
            subgroup.len(),
            yes(d.coop_in_compute)
        );
        for c in subgroup {
            println!("                  {}{}", coop_line(c), if c.saturating { "  (saturating)" } else { "" });
        }
    } else {
        println!("    matrix      : no matrix blocks exposed");
    }
    match d.host_import_alignment {
        Some(align) => println!("    host import : yes, alignment {align} bytes (base for a cross-device bridge)"),
        None => println!("    host import : no"),
    }
    println!();
}

pub fn run(gpu: &Gpu) -> Res<()> {
    let devices = gpu.devices()?;
    println!("OFA probe: {} Vulkan device(s)\n", devices.len());
    for (index, device) in devices.iter().enumerate() {
        print_device(index, device);
    }
    Ok(())
}
