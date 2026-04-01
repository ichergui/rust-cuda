/* DeviceQuery sample application: enumerate GPUs and print key attributes.
 *
 * This uses the CUDA driver API via `cust`; no kernels or `cuda_builder` are required.
 *
 */

use cust::device::{Device, DeviceAttribute};
use cust::error::CudaError;

fn format_bytes(n: usize) -> String {
    const KB: usize = 1024;
    const MB: usize = 1024 * KB;
    const GB: usize = 1024 * MB;
    if n >= GB && n % GB == 0 {
        format!("{} GBytes", n / GB)
    } else if n >= MB && n % MB == 0 {
        format!("{} MBytes", n / MB)
    } else if n >= KB && n % KB == 0 {
        format!("{} KBytes", n / KB)
    } else {
        format!("{n} bytes")
    }
}

fn format_uuid(bytes: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

fn compute_mode_name(v: i32) -> &'static str {
    // Matches `CUcomputemode` / `cudaComputeMode`.
    match v {
        0 => "Default (multiple host threads can use cudaSetDevice with this device)",
        1 => "Exclusive (deprecated; one context in the process)",
        2 => "Prohibited (no contexts can be created on this device)",
        3 => "Exclusive process (many threads in one process can use the device)",
        _ => "Unknown",
    }
}

fn print_device(ordinal: u32, device: Device) -> Result<(), CudaError> {
    let name = device.name()?;
    let total_mem = device.total_memory()?;
    let major = device.get_attribute(DeviceAttribute::ComputeCapabilityMajor)?;
    let minor = device.get_attribute(DeviceAttribute::ComputeCapabilityMinor)?;

    println!("Device {ordinal}: \"{name}\"");
    println!(
        "  CUDA Capability Major/Minor version number:    {}.{}",
        major, minor
    );
    println!(
        "  Total amount of global memory:                 {} ({total_mem} bytes)",
        format_bytes(total_mem)
    );

    let mp = device.get_attribute(DeviceAttribute::MultiprocessorCount)?;
    println!("  ({mp}) Multiprocessors");

    println!(
        "  GPU Max Clock rate:                            {} MHz ({:.2} GHz)",
        device.get_attribute(DeviceAttribute::ClockRate)? / 1000,
        device.get_attribute(DeviceAttribute::ClockRate)? as f64 / 1_000_000.0
    );
    println!(
        "  Memory Clock rate:                             {} Mhz",
        device.get_attribute(DeviceAttribute::MemoryClockRate)? / 1000
    );
    println!(
        "  Memory Bus Width:                              {}-bit",
        device.get_attribute(DeviceAttribute::GlobalMemoryBusWidth)?
    );
    println!(
        "  L2 Cache Size:                                 {} bytes",
        device.get_attribute(DeviceAttribute::L2CacheSize)?
    );

    println!(
        "  Max texture dimension size (x,y,z):            1D ({}) 2D ({}, {}) 3D ({}, {}, {})",
        device.get_attribute(DeviceAttribute::MaximumTexture1DWidth)?,
        device.get_attribute(DeviceAttribute::MaximumTexture2DWidth)?,
        device.get_attribute(DeviceAttribute::MaximumTexture2DHeight)?,
        device.get_attribute(DeviceAttribute::MaximumTexture3DWidth)?,
        device.get_attribute(DeviceAttribute::MaximumTexture3DHeight)?,
        device.get_attribute(DeviceAttribute::MaximumTexture3DDepth)?,
    );

    println!(
        "  Max layered 1D texture size:                  {} layers ({} dim)",
        device.get_attribute(DeviceAttribute::MaximumTexture1DLayeredLayers)?,
        device.get_attribute(DeviceAttribute::MaximumTexture1DLayeredWidth)?,
    );

    println!(
        "  Total amount of constant memory:               {} bytes",
        device.get_attribute(DeviceAttribute::TotalConstantMemory)?
    );
    println!(
        "  Total amount of shared memory per block:       {} bytes",
        device.get_attribute(DeviceAttribute::MaxSharedMemoryPerBlock)?
    );
    println!(
        "  Total shared memory per multiprocessor:        {} bytes",
        device.get_attribute(DeviceAttribute::MaxSharedMemoryPerMultiprocessor)?
    );
    println!(
        "  Total number of registers available per block: {}",
        device.get_attribute(DeviceAttribute::MaxRegistersPerBlock)?
    );
    println!(
        "  Warp size:                                     {}",
        device.get_attribute(DeviceAttribute::WarpSize)?
    );
    println!(
        "  Maximum number of threads per multiprocessor:  {}",
        device.get_attribute(DeviceAttribute::MaxThreadsPerMultiprocessor)?
    );
    println!(
        "  Maximum number of threads per block:           {}",
        device.get_attribute(DeviceAttribute::MaxThreadsPerBlock)?
    );
    println!(
        "  Max dimension size of a thread block (x,y,z):  ({}, {}, {})",
        device.get_attribute(DeviceAttribute::MaxBlockDimX)?,
        device.get_attribute(DeviceAttribute::MaxBlockDimY)?,
        device.get_attribute(DeviceAttribute::MaxBlockDimZ)?,
    );
    println!(
        "  Max dimension size of a grid size (x,y,z):    ({}, {}, {})",
        device.get_attribute(DeviceAttribute::MaxGridDimX)?,
        device.get_attribute(DeviceAttribute::MaxGridDimY)?,
        device.get_attribute(DeviceAttribute::MaxGridDimZ)?,
    );

    let cm = device.get_attribute(DeviceAttribute::ComputeMode)?;
    println!(
        "  Compute Mode:                                  {cm} ({})",
        compute_mode_name(cm)
    );

    println!(
        "  Concurrent copy and kernel execution:          {}",
        if device.get_attribute(DeviceAttribute::AsyncEngineCount)? > 1 {
            "Yes"
        } else {
            "No"
        }
    );

    let uuid = device.uuid()?;
    println!("  Device UUID:                                   {}", format_uuid(&uuid));

    println!(
        "  PCI Bus / Device location:                     bus {}, device {}",
        device.get_attribute(DeviceAttribute::PciBusId)?,
        device.get_attribute(DeviceAttribute::PciDeviceId)?,
    );

    println!(
        "  Integrated GPU sharing Host Memory:            {}",
        yes_no(device.get_attribute(DeviceAttribute::Integrated)? != 0)
    );
    println!(
        "  Support host page-locked memory mapping:       {}",
        yes_no(device.get_attribute(DeviceAttribute::CanMapHostMemory)? != 0)
    );
    println!(
        "  Device has ECC support:                        {}",
        yes_no(device.get_attribute(DeviceAttribute::EccEnabled)? != 0)
    );
    println!(
        "  Unified Addressing (UVA):                      {}",
        yes_no(device.get_attribute(DeviceAttribute::UnifiedAddressing)? != 0)
    );
    println!(
        "  Managed memory:                                {}",
        yes_no(device.get_attribute(DeviceAttribute::ManagedMemory)? != 0)
    );

    println!();
    Ok(())
}

fn yes_no(b: bool) -> &'static str {
    if b {
        "Yes"
    } else {
        "No"
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ctx = cust::quick_init();

    let n = Device::num_devices()?;
    if n == 0 {
        eprintln!("No CUDA-capable devices were detected.");
        std::process::exit(1);
    }

    println!("Detected {n} CUDA Capable device(s).\n");

    for ordinal in 0..n {
        let device = Device::get_device(ordinal)?;
        print_device(ordinal, device)?;
    }

    println!("Result = PASS");
    Ok(())
}
