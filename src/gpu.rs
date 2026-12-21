//! Thin layer over Vulkan: finding devices and what they can do, buffers, compute pipelines.
//!
//! Nothing here knows about models. A device is described by what it reports (extensions,
//! features, memory budget), never by its name, so one code path serves every vendor.

use ash::vk;
use std::collections::BTreeSet;
use std::ffi::{CStr, c_char};
use std::time::{Duration, Instant};

pub type Res<T> = Result<T, String>;

fn vkerr<T>(result: Result<T, vk::Result>, what: &str) -> Res<T> {
    result.map_err(|e| format!("{what}: {e:?}"))
}

fn at_least_1_3(version: u32) -> bool {
    (vk::api_version_major(version), vk::api_version_minor(version)) >= (1, 3)
}

pub fn version_string(version: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(version),
        vk::api_version_minor(version),
        vk::api_version_patch(version)
    )
}

/// Which family of kernels a device gets. Decided by capabilities alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Matrix blocks through VK_KHR_cooperative_matrix.
    Matrix,
    /// Hardware-accelerated packed 8-bit dot product, no matrix blocks.
    Dot,
    /// Plain float arithmetic only.
    Base,
    /// Below Vulkan 1.3 or no compute queue: OFA does not run here.
    Unsupported,
}

#[derive(Clone, Debug)]
pub struct Heap {
    pub size: u64,
    pub device_local: bool,
    /// What the driver says this process may use right now (VK_EXT_memory_budget).
    pub budget: Option<u64>,
    /// What this process already uses from the heap.
    pub usage: Option<u64>,
}

/// One size/type combination the card's matrix blocks accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopCfg {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: vk::ComponentTypeKHR,
    pub b: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
    pub saturating: bool,
    pub scope: vk::ScopeKHR,
}

pub fn component_name(t: vk::ComponentTypeKHR) -> String {
    match t {
        vk::ComponentTypeKHR::FLOAT16 => "f16".into(),
        vk::ComponentTypeKHR::FLOAT32 => "f32".into(),
        vk::ComponentTypeKHR::FLOAT64 => "f64".into(),
        vk::ComponentTypeKHR::SINT8 => "i8".into(),
        vk::ComponentTypeKHR::SINT16 => "i16".into(),
        vk::ComponentTypeKHR::SINT32 => "i32".into(),
        vk::ComponentTypeKHR::SINT64 => "i64".into(),
        vk::ComponentTypeKHR::UINT8 => "u8".into(),
        vk::ComponentTypeKHR::UINT16 => "u16".into(),
        vk::ComponentTypeKHR::UINT32 => "u32".into(),
        vk::ComponentTypeKHR::UINT64 => "u64".into(),
        // newer types than these bindings know; the numbers are from vulkan_core.h
        other => match other.as_raw() {
            1000141000 => "bf16".into(),
            1000491002 => "f8(e4m3)".into(),
            1000491003 => "f8(e5m2)".into(),
            1000672000 => "f6(e2m3)".into(),
            1000672001 => "f6(e3m2)".into(),
            1000672002 => "f4(e2m1)".into(),
            raw => format!("type#{raw}"),
        },
    }
}

#[derive(Clone, Debug, Default)]
pub struct Features {
    pub storage16: bool,
    pub storage8: bool,
    pub float16: bool,
    pub int8: bool,
    pub int_dot: bool,
    pub coop: bool,
    pub subgroup_size_control: bool,
    pub full_subgroups: bool,
    pub memory_model: bool,
    pub maintenance4: bool,
}

/// The subgroup size the matrix-block shaders are written for: 32 invocations, which NVIDIA's
/// cards run by default and AMD's RDNA cards on request (their default is 64).
pub const MATRIX_SUBGROUP: u32 = 32;

#[derive(Clone, Debug, Default)]
pub struct DeviceInfo {
    pub pd: vk::PhysicalDevice,
    pub name: String,
    pub vendor_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub driver_name: String,
    pub driver_info: String,
    pub extensions: BTreeSet<String>,
    pub heaps: Vec<Heap>,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub required_subgroup_in_compute: bool,
    pub feat: Features,
    /// Is the packed 8-bit dot product of signed by signed bytes done in hardware (not emulated
    /// by the driver)?
    pub dot_accelerated: bool,
    /// The same for signed by unsigned bytes. Some cards accelerate only one of the two.
    pub dot_mixed_accelerated: bool,
    pub coop: Vec<CoopCfg>,
    pub coop_in_compute: bool,
    /// Alignment for importing host memory (VK_EXT_external_memory_host), the base of a cross-device bridge.
    pub host_import_alignment: Option<u64>,
    pub compute_queue_family: Option<u32>,
    /// The largest single buffer a shader can see (storage buffer range and allocation size limits).
    pub max_buffer_bytes: u64,
    pub max_push_constant_bytes: u32,
    /// Bytes of shared memory one workgroup of a compute shader may declare.
    pub max_shared_memory_bytes: u32,
    /// The most invocations one workgroup may have.
    pub max_workgroup_invocations: u32,
}

impl DeviceInfo {
    pub fn vendor(&self) -> &'static str {
        match self.vendor_id {
            0x1002 => "AMD",
            0x10DE => "NVIDIA",
            0x8086 => "Intel",
            0x5143 => "Qualcomm",
            0x13B5 => "ARM",
            0x106B => "Apple",
            0x1414 => "Microsoft",
            _ => "unknown vendor",
        }
    }

    pub fn kind(&self) -> &'static str {
        match self.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
            vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
            vk::PhysicalDeviceType::CPU => "software",
            _ => "other",
        }
    }

    pub fn usable(&self) -> bool {
        at_least_1_3(self.api_version) && self.compute_queue_family.is_some()
    }

    /// The f16 x f16 matrix configuration to use: 32-bit accumulation if the card has it, else 16-bit.
    pub fn coop_f16(&self) -> Option<CoopCfg> {
        let fits = |c: &&CoopCfg| {
            c.scope == vk::ScopeKHR::SUBGROUP
                && c.a == vk::ComponentTypeKHR::FLOAT16
                && c.b == vk::ComponentTypeKHR::FLOAT16
                && c.c == c.result
        };
        let pick = |acc: vk::ComponentTypeKHR| {
            self.coop.iter().filter(fits).filter(|c| c.result == acc).max_by_key(|c| c.m * c.n * c.k).copied()
        };
        pick(vk::ComponentTypeKHR::FLOAT32).or_else(|| pick(vk::ComponentTypeKHR::FLOAT16))
    }

    pub fn tier(&self) -> Tier {
        if !self.usable() {
            return Tier::Unsupported;
        }
        let f = &self.feat;
        let matrix_ready = f.coop
            && self.coop_in_compute
            && f.float16
            && f.storage16
            && f.memory_model
            && f.maintenance4
            && self.runs_subgroups_of(MATRIX_SUBGROUP)
            && self.coop_f16().is_some();
        if matrix_ready {
            Tier::Matrix
        } else if f.int_dot && (self.dot_accelerated || self.dot_mixed_accelerated) {
            Tier::Dot
        } else {
            Tier::Base
        }
    }

    /// Whether a compute shader can be held to full subgroups of exactly `size` invocations:
    /// where that is the only size the card has (NVIDIA's 32), or where it takes a required size
    /// for compute shaders and `size` is in its range. AMD's RDNA cards report 64 as their
    /// default and run 32 on request; GCN cards run 64 only.
    pub fn runs_subgroups_of(&self, size: u32) -> bool {
        let only_size = self.min_subgroup_size == size && self.max_subgroup_size == size;
        let on_request = self.feat.subgroup_size_control
            && self.required_subgroup_in_compute
            && (self.min_subgroup_size..=self.max_subgroup_size).contains(&size);
        self.feat.full_subgroups && (only_size || on_request)
    }

    /// Device-local memory this process may still take, by the driver's own budget.
    /// None when the driver does not report a budget.
    pub fn free_device_memory(&self) -> Option<u64> {
        let mut total = 0u64;
        for heap in self.heaps.iter().filter(|h| h.device_local) {
            // some drivers report a budget larger than the heap itself: the heap size is the hard limit
            total += heap.budget?.min(heap.size).saturating_sub(heap.usage?);
        }
        Some(total)
    }
}

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
}

impl Gpu {
    pub fn new(validate: bool) -> Res<Self> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan is not installed on this system: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"ofa").api_version(vk::API_VERSION_1_3);
        let layers: Vec<*const c_char> =
            if validate { vec![c"VK_LAYER_KHRONOS_validation".as_ptr()] } else { Vec::new() };
        let create = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers);
        let instance = vkerr(unsafe { entry.create_instance(&create, None) }, "create Vulkan instance")?;
        Ok(Self { entry, instance })
    }

    pub fn devices(&self) -> Res<Vec<DeviceInfo>> {
        let handles = vkerr(unsafe { self.instance.enumerate_physical_devices() }, "list devices")?;
        let mut devices = handles.into_iter().map(|pd| self.describe(pd)).collect::<Res<Vec<_>>>()?;
        // The loader's order changes from run to run. Sort so that an index always means the same
        // device: discrete cards first, then integrated ones, then the rest; ties by vendor and name.
        let rank = |d: &DeviceInfo| match d.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            _ => 3,
        };
        devices.sort_by(|a, b| (rank(a), a.vendor_id, &a.name).cmp(&(rank(b), b.vendor_id, &b.name)));
        Ok(devices)
    }

    fn describe(&self, pd: vk::PhysicalDevice) -> Res<DeviceInfo> {
        let inst = &self.instance;
        let base = unsafe { inst.get_physical_device_properties(pd) };
        let name = base.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();

        let extensions: BTreeSet<String> =
            vkerr(unsafe { inst.enumerate_device_extension_properties(pd) }, "list device extensions")?
                .iter()
                .filter_map(|e| e.extension_name_as_c_str().ok())
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        let has = |name: &CStr| extensions.contains(&*name.to_string_lossy());
        let has_coop = has(ash::khr::cooperative_matrix::NAME);
        let has_budget = has(ash::ext::memory_budget::NAME);
        let has_host = has(ash::ext::external_memory_host::NAME);

        let compute_queue_family = unsafe { inst.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|i| i as u32);

        let mut info = DeviceInfo {
            pd,
            name,
            vendor_id: base.vendor_id,
            device_type: base.device_type,
            api_version: base.api_version,
            driver_name: String::new(),
            driver_info: String::new(),
            extensions,
            heaps: Vec::new(),
            subgroup_size: 0,
            min_subgroup_size: 0,
            max_subgroup_size: 0,
            required_subgroup_in_compute: false,
            feat: Features::default(),
            dot_accelerated: false,
            dot_mixed_accelerated: false,
            coop: Vec::new(),
            coop_in_compute: false,
            host_import_alignment: None,
            compute_queue_family,
            max_buffer_bytes: base.limits.max_storage_buffer_range as u64,
            max_push_constant_bytes: base.limits.max_push_constants_size,
            max_shared_memory_bytes: base.limits.max_compute_shared_memory_size,
            max_workgroup_invocations: base.limits.max_compute_work_group_invocations,
        };

        // memory heaps, with the driver's live budget where it reports one
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let memory = {
            let mut mem2 = vk::PhysicalDeviceMemoryProperties2::default();
            if has_budget {
                mem2 = mem2.push_next(&mut budget);
            }
            unsafe { inst.get_physical_device_memory_properties2(pd, &mut mem2) };
            mem2.memory_properties
        };
        for i in 0..memory.memory_heap_count as usize {
            let heap = memory.memory_heaps[i];
            info.heaps.push(Heap {
                size: heap.size,
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget: has_budget.then_some(budget.heap_budget[i]),
                usage: has_budget.then_some(budget.heap_usage[i]),
            });
        }

        if !at_least_1_3(base.api_version) {
            return Ok(info);
        }

        // properties
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p_coop = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut p_host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        {
            let mut p2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p12).push_next(&mut p13);
            if has_coop {
                p2 = p2.push_next(&mut p_coop);
            }
            if has_host {
                p2 = p2.push_next(&mut p_host);
            }
            unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        }
        info.driver_name = p12.driver_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        info.driver_info = p12.driver_info_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        info.max_buffer_bytes = info.max_buffer_bytes.min(p11.max_memory_allocation_size);
        info.subgroup_size = p11.subgroup_size;
        info.min_subgroup_size = p13.min_subgroup_size;
        info.max_subgroup_size = p13.max_subgroup_size;
        info.required_subgroup_in_compute = p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        info.dot_accelerated = p13.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE;
        info.dot_mixed_accelerated = p13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE;
        info.coop_in_compute =
            has_coop && p_coop.cooperative_matrix_supported_stages.contains(vk::ShaderStageFlags::COMPUTE);
        info.host_import_alignment = has_host.then_some(p_host.min_imported_host_pointer_alignment);

        // features
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        {
            let mut f2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
            if has_coop {
                f2 = f2.push_next(&mut f_coop);
            }
            unsafe { inst.get_physical_device_features2(pd, &mut f2) };
        }
        info.feat = Features {
            storage16: f11.storage_buffer16_bit_access == vk::TRUE,
            storage8: f12.storage_buffer8_bit_access == vk::TRUE,
            float16: f12.shader_float16 == vk::TRUE,
            int8: f12.shader_int8 == vk::TRUE,
            int_dot: f13.shader_integer_dot_product == vk::TRUE,
            coop: has_coop && f_coop.cooperative_matrix == vk::TRUE,
            subgroup_size_control: f13.subgroup_size_control == vk::TRUE,
            full_subgroups: f13.compute_full_subgroups == vk::TRUE,
            memory_model: f12.vulkan_memory_model == vk::TRUE,
            maintenance4: f13.maintenance4 == vk::TRUE,
        };

        if info.feat.coop {
            let loader = ash::khr::cooperative_matrix::Instance::new(&self.entry, inst);
            let list = vkerr(
                unsafe { loader.get_physical_device_cooperative_matrix_properties(pd) },
                "list cooperative matrix configurations",
            )?;
            info.coop = list
                .iter()
                .map(|p| CoopCfg {
                    m: p.m_size,
                    n: p.n_size,
                    k: p.k_size,
                    a: p.a_type,
                    b: p.b_type,
                    c: p.c_type,
                    result: p.result_type,
                    saturating: p.saturating_accumulation == vk::TRUE,
                    scope: p.scope,
                })
                .collect();
        }
        Ok(info)
    }

    /// Opens a device with every feature OFA's kernels may use and the device has.
    pub fn open(&self, info: &DeviceInfo) -> Res<Device> {
        if !info.usable() {
            return Err(format!("{}: needs Vulkan 1.3 and a compute queue", info.name));
        }
        let qfi = info.compute_queue_family.unwrap();
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&priorities)];
        let f = &info.feat;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(f.storage16);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(f.storage8)
            .shader_float16(f.float16)
            .shader_int8(f.int8)
            .vulkan_memory_model(f.memory_model);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .shader_integer_dot_product(f.int_dot)
            .subgroup_size_control(f.subgroup_size_control)
            .compute_full_subgroups(f.full_subgroups)
            .maintenance4(f.maintenance4);
        let mut f_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut extensions: Vec<*const c_char> = Vec::new();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        if f.coop {
            extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            f2 = f2.push_next(&mut f_coop);
        }
        if info.extensions.contains(&*ash::ext::memory_budget::NAME.to_string_lossy()) {
            extensions.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut f2);
        let dev = vkerr(unsafe { self.instance.create_device(info.pd, &create, None) }, "open device")?;
        let queue = unsafe { dev.get_device_queue(qfi, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(qfi);
        let pool = vkerr(unsafe { dev.create_command_pool(&pool_info, None) }, "create command pool")?;
        let memory = unsafe { self.instance.get_physical_device_memory_properties(info.pd) };
        Ok(Device { info: info.clone(), dev, queue, pool, memory })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

pub struct Buffer {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
}

pub struct Pipeline {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    /// One or more descriptor sets with the same layout, so one pipeline can be pointed at
    /// different buffers from dispatch to dispatch.
    sets: Vec<vk::DescriptorSet>,
}

pub struct Device {
    pub info: DeviceInfo,
    pub dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    memory: vk::PhysicalDeviceMemoryProperties,
}

/// Where a buffer's memory should be.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// The card's own memory: fastest for shaders, not visible to the processor.
    Card,
    /// System memory the processor writes and the card reads (write-combined is fine).
    Upload,
    /// System memory the card writes and the processor reads: cached if at all possible,
    /// because reading uncached memory from the processor is very slow.
    Readback,
}

impl Device {
    /// The first memory type with all of `want`, trying in turn: with `prefer` and none of
    /// `avoid`, with `prefer`, without `avoid`, and finally with just `want`.
    fn memory_type(
        &self,
        allowed: u32,
        want: vk::MemoryPropertyFlags,
        prefer: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let has = |i: usize, flags: vk::MemoryPropertyFlags| allowed & (1 << i) != 0 && types[i].property_flags.contains(flags);
        let clean = |i: usize| !types[i].property_flags.intersects(avoid);
        let n = types.len();
        (0..n)
            .find(|&i| has(i, want | prefer) && clean(i))
            .or_else(|| (0..n).find(|&i| has(i, want | prefer)))
            .or_else(|| (0..n).find(|&i| has(i, want) && clean(i)))
            .or_else(|| (0..n).find(|&i| has(i, want)))
            .map(|i| i as u32)
    }

    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, place: Place) -> Res<Buffer> {
        let create = vk::BufferCreateInfo::default().size(size.max(4)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = vkerr(unsafe { self.dev.create_buffer(&create, None) }, "create buffer")?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let none = vk::MemoryPropertyFlags::empty();
        let (want, prefer, avoid) = match place {
            Place::Card => (vk::MemoryPropertyFlags::DEVICE_LOCAL, none, vk::MemoryPropertyFlags::HOST_VISIBLE),
            Place::Upload => (host, none, none),
            Place::Readback => (host, vk::MemoryPropertyFlags::HOST_CACHED, none),
        };
        let type_index = self
            .memory_type(req.memory_type_bits, want, prefer, avoid)
            .ok_or_else(|| "no suitable memory type for a buffer".to_string())?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
        let mem = match unsafe { self.dev.allocate_memory(&alloc, None) } {
            Ok(mem) => mem,
            Err(e) => {
                unsafe { self.dev.destroy_buffer(buf, None) };
                return Err(format!("allocate {} MB: {e:?}", req.size >> 20));
            }
        };
        vkerr(unsafe { self.dev.bind_buffer_memory(buf, mem, 0) }, "bind buffer memory")?;
        Ok(Buffer { buf, mem, size })
    }

    /// A buffer in the card's own memory, usable by shaders and as a copy source/target.
    pub fn card_buffer(&self, size: u64) -> Res<Buffer> {
        self.buffer(
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            Place::Card,
        )
    }

    /// A buffer in system memory that the processor writes and the card copies from.
    fn upload_buffer(&self, size: u64) -> Res<Buffer> {
        self.buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, Place::Upload)
    }

    /// A buffer in system memory that the card copies into and the processor reads, in cached
    /// memory where the card offers it.
    pub fn readback_buffer(&self, size: u64) -> Res<Buffer> {
        self.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, Place::Readback)
    }

    /// Maps a host buffer for as long as it lives. The pointer is valid for `buffer.size` bytes.
    pub fn map(&self, buffer: &Buffer) -> Res<*mut u8> {
        let ptr = vkerr(
            unsafe { self.dev.map_memory(buffer.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) },
            "map memory",
        )?;
        Ok(ptr as *mut u8)
    }

    pub fn free(&self, buffer: Buffer) {
        unsafe {
            self.dev.destroy_buffer(buffer.buf, None);
            self.dev.free_memory(buffer.mem, None);
        }
    }

    /// Records one command buffer, submits it and waits. Returns the time from submit to completion.
    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Res<Duration> {
        unsafe {
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cb = vkerr(self.dev.allocate_command_buffers(&alloc), "allocate command buffer")?[0];
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            vkerr(self.dev.begin_command_buffer(cb, &begin), "begin command buffer")?;
            record(cb);
            vkerr(self.dev.end_command_buffer(cb), "end command buffer")?;
            let fence = vkerr(self.dev.create_fence(&vk::FenceCreateInfo::default(), None), "create fence")?;
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let start = Instant::now();
            let submitted = self.dev.queue_submit(self.queue, &submit, fence);
            let waited = match submitted {
                Ok(()) => self.dev.wait_for_fences(&[fence], true, 60_000_000_000),
                Err(e) => Err(e),
            };
            let elapsed = start.elapsed();
            self.dev.destroy_fence(fence, None);
            self.dev.free_command_buffers(self.pool, &cbs);
            vkerr(waited, "run on the GPU")?;
            Ok(elapsed)
        }
    }

    /// Records work once, to run any number of times with `run_recorded`.
    pub fn prerecord(&self, fill: impl FnOnce(&Recorder)) -> Res<Recorded> {
        unsafe {
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cb = vkerr(self.dev.allocate_command_buffers(&alloc), "allocate command buffer")?[0];
            let recorded = Recorded { cb };
            let begun = self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default());
            if begun.is_ok() {
                fill(&Recorder { dev: self, cb });
            }
            if let Err(e) = begun.and_then(|()| self.dev.end_command_buffer(cb)) {
                self.free_recorded(recorded);
                return Err(format!("record a command buffer: {e:?}"));
            }
            Ok(recorded)
        }
    }

    /// Writes `data` at the start of `target`, a buffer on the card, then runs the recorded
    /// work, and waits. Returns the time from submit to completion.
    pub fn run_recorded(&self, recorded: &Recorded, target: &Buffer, data: &[u8]) -> Res<Duration> {
        unsafe {
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let first = vkerr(self.dev.allocate_command_buffers(&alloc), "allocate command buffer")?[0];
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            vkerr(self.dev.begin_command_buffer(first, &begin), "begin command buffer")?;
            Recorder { dev: self, cb: first }.update(target, data);
            vkerr(self.dev.end_command_buffer(first), "end command buffer")?;
            let fence = vkerr(self.dev.create_fence(&vk::FenceCreateInfo::default(), None), "create fence")?;
            let cbs = [first, recorded.cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let start = Instant::now();
            let submitted = self.dev.queue_submit(self.queue, &submit, fence);
            let waited = match submitted {
                Ok(()) => self.dev.wait_for_fences(&[fence], true, 60_000_000_000),
                Err(e) => Err(e),
            };
            let elapsed = start.elapsed();
            self.dev.destroy_fence(fence, None);
            self.dev.free_command_buffers(self.pool, &[first]);
            vkerr(waited, "run on the GPU")?;
            Ok(elapsed)
        }
    }

    pub fn free_recorded(&self, recorded: Recorded) {
        unsafe { self.dev.free_command_buffers(self.pool, &[recorded.cb]) };
    }

    pub fn upload(&self, target: &Buffer, data: &[u8]) -> Res<()> {
        self.upload_at(target, 0, data)
    }

    /// Copies `data` into the buffer starting at byte `offset`.
    pub fn upload_at(&self, target: &Buffer, offset: u64, data: &[u8]) -> Res<()> {
        let size = data.len() as u64;
        if size == 0 {
            return Ok(());
        }
        if offset.checked_add(size).is_none_or(|end| end > target.size) {
            return Err("upload does not fit in the buffer".into());
        }
        let stage = self.upload_buffer(size)?;
        let result = (|| {
            unsafe {
                let ptr = vkerr(self.dev.map_memory(stage.mem, 0, size, vk::MemoryMapFlags::empty()), "map memory")?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
                self.dev.unmap_memory(stage.mem);
            }
            let region = [vk::BufferCopy::default().dst_offset(offset).size(size)];
            self.submit(|cb| unsafe { self.dev.cmd_copy_buffer(cb, stage.buf, target.buf, &region) })?;
            Ok(())
        })();
        self.free(stage);
        result
    }

    /// Copies 32-bit words into the buffer starting at word `first`, in pieces, so that a large
    /// tensor never needs a staging buffer of its full size.
    pub fn upload_words(&self, target: &Buffer, first: u64, words: &[u32]) -> Res<()> {
        const PIECE: usize = 16 << 20; // 64 MB of words
        for (i, piece) in words.chunks(PIECE).enumerate() {
            let bytes = unsafe { std::slice::from_raw_parts(piece.as_ptr() as *const u8, piece.len() * 4) };
            self.upload_at(target, (first + (i * PIECE) as u64) * 4, bytes)?;
        }
        Ok(())
    }

    pub fn download(&self, source: &Buffer) -> Res<Vec<u8>> {
        let size = source.size;
        let stage = self.readback_buffer(size)?;
        let result = (|| {
            let region = [vk::BufferCopy::default().size(size)];
            self.submit(|cb| unsafe { self.dev.cmd_copy_buffer(cb, source.buf, stage.buf, &region) })?;
            let mut out = vec![0u8; size as usize];
            unsafe {
                let ptr = vkerr(self.dev.map_memory(stage.mem, 0, size, vk::MemoryMapFlags::empty()), "map memory")?;
                std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), out.len());
                self.dev.unmap_memory(stage.mem);
            }
            Ok(out)
        })();
        self.free(stage);
        result
    }

    /// A compute pipeline over `buffers` storage buffers (bindings 0..n of set 0).
    /// `spec` are the specialization constants with ids 0..n. With `one_subgroup` the stage is
    /// required to run full subgroups of exactly that size. `push_bytes` is the size of the
    /// shader's push constant block (0 for none). `sets` is how many descriptor sets to make.
    pub fn pipeline(
        &self,
        spirv: &[u8],
        spec: &[u32],
        buffers: u32,
        one_subgroup: Option<u32>,
        push_bytes: u32,
        sets: u32,
    ) -> Res<Pipeline> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv)).map_err(|e| format!("bad SPIR-V: {e}"))?;
        unsafe {
            let module = vkerr(
                self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None),
                "create shader module",
            )?;
            let bindings: Vec<_> = (0..buffers)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = vkerr(
                self.dev.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                ),
                "create descriptor layout",
            )?;
            let set_layouts = [set_layout];
            let push_ranges =
                [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push_bytes)];
            let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            if push_bytes > 0 {
                layout_info = layout_info.push_constant_ranges(&push_ranges);
            }
            let layout = vkerr(self.dev.create_pipeline_layout(&layout_info, None), "create pipeline layout")?;

            let entries: Vec<_> = (0..spec.len() as u32)
                .map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(i * 4).size(4))
                .collect();
            let spec_bytes: Vec<u8> = spec.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let spec_info = vk::SpecializationInfo::default().map_entries(&entries).data(&spec_bytes);
            let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec_info);
            if let Some(size) = one_subgroup {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                if self.info.required_subgroup_in_compute && self.info.feat.subgroup_size_control {
                    subgroup = subgroup.required_subgroup_size(size);
                    stage = stage.push_next(&mut subgroup);
                }
            }
            let create = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let pipeline = match self.dev.create_compute_pipelines(vk::PipelineCache::null(), &create, None) {
                Ok(pipelines) => pipelines[0],
                Err((_, e)) => {
                    self.dev.destroy_pipeline_layout(layout, None);
                    self.dev.destroy_descriptor_set_layout(set_layout, None);
                    self.dev.destroy_shader_module(module, None);
                    return Err(format!("create compute pipeline: {e:?}"));
                }
            };

            let sets = sets.max(1);
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(buffers * sets)];
            let desc_pool = vkerr(
                self.dev.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(sets).pool_sizes(&sizes),
                    None,
                ),
                "create descriptor pool",
            )?;
            let layouts = vec![set_layout; sets as usize];
            let sets = vkerr(
                self.dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&layouts),
                ),
                "allocate descriptor sets",
            )?;
            Ok(Pipeline { module, set_layout, layout, pipeline, desc_pool, sets })
        }
    }

    /// Points descriptor set `set` of the pipeline at these buffers (bindings 0..n).
    pub fn bind(&self, pipeline: &Pipeline, set: usize, buffers: &[&Buffer]) {
        let infos: Vec<_> = buffers
            .iter()
            .map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buf).offset(0).range(vk::WHOLE_SIZE)])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(pipeline.sets[set])
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.dev.update_descriptor_sets(&writes, &[]) };
    }

    /// Records any number of dispatches and copies into one command buffer, runs it and waits.
    pub fn record(&self, fill: impl FnOnce(&Recorder)) -> Res<Duration> {
        self.submit(|cb| fill(&Recorder { dev: self, cb }))
    }

    /// Runs the pipeline over `groups` workgroups and returns the time from submit to completion.
    pub fn run(&self, pipeline: &Pipeline, groups: (u32, u32, u32)) -> Res<Duration> {
        self.submit(|cb| unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            self.dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[pipeline.sets[0]],
                &[],
            );
            self.dev.cmd_dispatch(cb, groups.0, groups.1, groups.2);
        })
    }

    pub fn destroy(&self, pipeline: Pipeline) {
        unsafe {
            self.dev.destroy_descriptor_pool(pipeline.desc_pool, None);
            self.dev.destroy_pipeline(pipeline.pipeline, None);
            self.dev.destroy_pipeline_layout(pipeline.layout, None);
            self.dev.destroy_descriptor_set_layout(pipeline.set_layout, None);
            self.dev.destroy_shader_module(pipeline.module, None);
        }
    }
}

/// Work recorded once by `Device::prerecord`.
pub struct Recorded {
    cb: vk::CommandBuffer,
}

/// One command buffer being filled. Work recorded here runs in order when the buffer is submitted.
pub struct Recorder<'a> {
    dev: &'a Device,
    cb: vk::CommandBuffer,
}

impl Recorder<'_> {
    /// Runs the pipeline with its descriptor set number `set`.
    pub fn dispatch(&self, pipeline: &Pipeline, set: usize, push: &[u8], groups: (u32, u32, u32)) {
        let dev = &self.dev.dev;
        unsafe {
            dev.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            dev.cmd_bind_descriptor_sets(
                self.cb,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[pipeline.sets[set]],
                &[],
            );
            if !push.is_empty() {
                dev.cmd_push_constants(self.cb, pipeline.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.cmd_dispatch(self.cb, groups.0, groups.1, groups.2);
        }
    }

    /// Makes everything written by the shaders so far visible to the shaders and copies that follow.
    pub fn barrier(&self) {
        let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ,
        )];
        unsafe {
            self.dev.dev.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Writes a few bytes (a multiple of 4) at the start of a buffer on the card and makes
    /// them visible to the shaders that follow.
    pub fn update(&self, target: &Buffer, data: &[u8]) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)];
        unsafe {
            self.dev.dev.cmd_update_buffer(self.cb, target.buf, 0, data);
            self.dev.dev.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    pub fn copy(&self, source: &Buffer, source_offset: u64, target: &Buffer, target_offset: u64, size: u64) {
        let region = [vk::BufferCopy::default().src_offset(source_offset).dst_offset(target_offset).size(size)];
        unsafe { self.dev.dev.cmd_copy_buffer(self.cb, source.buf, target.buf, &region) };
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}
