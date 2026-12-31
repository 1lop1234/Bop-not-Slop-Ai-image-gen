//! Advisory hardware snapshot for Setup. Never execute a downloaded or
//! user-selected worker just to draw the first frame.
use std::{
    io::Read,
    path::PathBuf,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Host {
    memory: Option<(u64, u64)>, // total and available bytes
    displays: Vec<String>,
    vulkan: bool,
}

#[cfg(windows)]
fn host() -> Host {
    use windows_sys::Win32::{
        Graphics::Gdi::{DISPLAY_DEVICE_MIRRORING_DRIVER, DISPLAY_DEVICEW, EnumDisplayDevicesW},
        System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
    };
    let mut result = Host {
        vulkan: system32().is_some_and(|p| p.join("vulkan-1.dll").is_file()),
        ..Host::default()
    };
    let mut memory = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: initialized, sized output buffer lives through this synchronous call.
    if unsafe { GlobalMemoryStatusEx(&mut memory) } != 0 {
        result.memory = Some((memory.ullTotalPhys, memory.ullAvailPhys));
    }
    for index in 0..64 {
        let mut device = DISPLAY_DEVICEW {
            cb: size_of::<DISPLAY_DEVICEW>() as u32,
            ..Default::default()
        };
        // SAFETY: null selects adapters. device is a sized, writable DISPLAY_DEVICEW.
        if unsafe { EnumDisplayDevicesW(std::ptr::null(), index, &mut device, 0) } == 0 {
            break;
        }
        if device.StateFlags & DISPLAY_DEVICE_MIRRORING_DRIVER != 0 {
            continue;
        }
        let n = device
            .DeviceString
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(device.DeviceString.len());
        let name = String::from_utf16_lossy(&device.DeviceString[..n]);
        if !name.is_empty() && !result.displays.contains(&name) {
            result.displays.push(name);
        }
    }
    result
}

#[cfg(target_os = "linux")]
fn host() -> Host {
    use std::fs;
    let mut host = Host::default();
    if let Ok(mem) = fs::read_to_string("/proc/meminfo") {
        let bytes = |name: &str| {
            mem.lines().find_map(|line| {
                let ki_b = line
                    .strip_prefix(name)?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()?;
                ki_b.checked_mul(1024)
            })
        };
        if let (Some(mut total), Some(mut avail)) = (bytes("MemTotal:"), bytes("MemAvailable:")) {
            let usage = |name: &str| {
                fs::read_to_string(format!("/sys/fs/cgroup/memory.{name}"))
                    .ok()?
                    .trim()
                    .parse::<u64>()
                    .ok()
            };
            if let (Some(limit), Some(used)) = (usage("max"), usage("current"))
                && limit < total
            {
                total = limit;
                // The cgroup charges the filesystem cache as memory too.
                // Estimate the working set by excluding inactive file pages.
                let cached = fs::read_to_string("/sys/fs/cgroup/memory.stat")
                    .ok()
                    .and_then(|stat| {
                        stat.lines()
                            .find_map(|l| l.strip_prefix("inactive_file ")?.parse::<u64>().ok())
                    })
                    .unwrap_or(0);
                avail = avail.min(limit.saturating_sub(used.saturating_sub(cached)));
            }
            host.memory = Some((total, avail));
        }
    }
    if let Ok(devices) = fs::read_dir("/sys/class/drm") {
        for device in devices
            .flatten()
            .filter(|d| d.file_name().to_string_lossy().starts_with("renderD"))
        {
            let dir = device.path().join("device");
            if std::path::Path::new("/dev/dri")
                .join(device.file_name())
                .exists()
            {
                host.vulkan = true;
            }
            let vendor = fs::read_to_string(dir.join("vendor")).unwrap_or_default();
            let label = match vendor.trim() {
                "0x8086" => "Intel",
                "0x1002" => "AMD",
                "0x10de" => "NVIDIA",
                _ => continue,
            };
            let name = fs::read_to_string(dir.join("product_name")).unwrap_or_default();
            let id = fs::read_to_string(dir.join("device")).unwrap_or_default();
            let model = if name.trim().is_empty() {
                id.trim()
            } else {
                name.trim()
            };
            host.displays.push(format!("{label} {model}"));
        }
    }
    host
}

#[cfg(not(any(windows, target_os = "linux")))]
fn host() -> Host {
    Host::default()
}

#[cfg(windows)]
fn system32() -> Option<PathBuf> {
    std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("System32"))
}

fn smi_path() -> Option<PathBuf> {
    // Only probe a driver utility in a standard location, never a binary
    // alongside a portable studio in the Downloads directory.
    #[cfg(windows)]
    let paths = [
        system32().map(|p| p.join("nvidia-smi.exe")),
        std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .map(|p| p.join("NVIDIA Corporation/NVSMI/nvidia-smi.exe")),
    ];
    #[cfg(not(windows))]
    let paths = [
        "/usr/bin/nvidia-smi",
        "/usr/local/bin/nvidia-smi",
        "/usr/lib/wsl/lib/nvidia-smi",
    ]
    .map(|s| Some(PathBuf::from(s)));
    paths
        .into_iter()
        .flatten()
        .find(|p| p.is_absolute() && p.is_file())
}

fn nvidia_report() -> Option<String> {
    if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| matches!(v.trim(), "" | "-1")) {
        return None;
    }
    let path = smi_path()?;
    let mut child = crate::runtime::hidden(Command::new(path).args([
        "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]))
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .spawn()
    .ok()?;
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                let mut report = String::new();
                child
                    .stdout
                    .take()?
                    .take(16384)
                    .read_to_string(&mut report)
                    .ok()?;
                return Some(report);
            }
            Ok(Some(_)) => return None,
            Ok(None) if started.elapsed() < Duration::from_secs(3) => {
                thread::sleep(Duration::from_millis(30))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[derive(Debug)]
struct Gpu<'a> {
    name: &'a str,
    memory: Option<(u32, u32)>,
    cap: Option<(u32, u32)>,
    driver: &'a str,
}

fn gpu(row: &str) -> Option<Gpu<'_>> {
    let mut fields = row.rsplitn(5, ',').map(str::trim);
    let driver = fields.next()?;
    let cap = fields
        .next()?
        .split_once('.')
        .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)));
    let free = fields.next()?.parse::<u32>().ok();
    let total = fields.next()?.parse::<u32>().ok();
    let name = fields.next()?;
    if name.is_empty() {
        return None;
    }
    let memory = total.zip(free).filter(|(t, f)| *t > 0 && f <= t);
    Some(Gpu {
        name,
        memory,
        cap,
        driver,
    })
}

fn summarize(host: Host, report: &str, metal: bool) -> (String, u32) {
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    let mut lines = vec![format!("{} · {threads} threads", std::env::consts::ARCH)];
    if let Some((total, available)) = host.memory {
        const GIB: f64 = 1_073_741_824.;
        lines.push(format!(
            "RAM · {:.1} of {:.1} GiB available",
            available as f64 / GIB,
            total as f64 / GIB
        ));
    }
    let cards = report.lines().filter_map(gpu).collect::<Vec<_>>();
    lines.extend(
        host.displays
            .into_iter()
            .filter(|d| cards.is_empty() || !d.to_ascii_lowercase().contains("nvidia")),
    );
    for adapter in &cards {
        lines.push(adapter.name.to_owned());
        if let Some((total, free)) = adapter.memory {
            lines.push(format!("VRAM · {free} of {total} MiB free"));
        }
        if let Some((major, minor)) = adapter.cap {
            lines.push(format!(
                "Compute {major}.{minor} · driver {}",
                adapter.driver
            ));
        }
    }
    // Never sum adapter memory. The worker selects its first visible device,
    // and CUDA's enumeration order may differ from nvidia-smi on multi-GPU hosts.
    let device = if cards.len() == 1 && report.lines().count() == 1 {
        cards.first()
    } else {
        None
    };
    let renderer = if metal {
        "Metal"
    } else if host.vulkan {
        "Try Vulkan · CPU fallback"
    } else if !cards.is_empty() {
        "CUDA with matching drivers or CPU"
    } else {
        "CPU where available"
    };
    let training = if metal {
        "Try Metal on Apple Silicon"
    } else if cards.len() > 1 {
        "Check the selected CUDA device for BF16 support. CPU is the default on x64."
    } else {
        match device.and_then(|g| g.cap) {
            Some((0..=7, _)) => {
                "Use CPU. This GPU lacks native BF16. The v2 CUDA trainer offers experimental FP32 with a higher memory cost."
            }
            Some(_) => {
                "CUDA candidate · requires a compatible trainer, libraries and sufficient VRAM."
            }
            None => "Use CPU on x64. CUDA training requires a verified BF16 device.",
        }
    };
    lines.push(format!("Render  ·  {renderer}"));
    lines.push(format!("Train  ·  {training}"));
    (
        lines.join("\n"),
        device.and_then(|g| g.memory).map_or(0, |(_, free)| free),
    )
}

/// Run on a background thread. The value is a snapshot, not a reservation.
pub fn detect() -> (String, u32, Option<u64>) {
    let host = host();
    let report = nvidia_report().unwrap_or_default();
    let available = host.memory.map(|(_, free)| free);
    let (description, vram) = summarize(
        host,
        &report,
        cfg!(all(target_os = "macos", target_arch = "aarch64")),
    );
    (description, vram, available)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pascal_renders_independently_of_bf16_training() {
        let (description, free) = summarize(
            Host {
                vulkan: true,
                ..Default::default()
            },
            "NVIDIA GeForce GTX 1070, 8192, 5917, 6.1, 570.1",
            false,
        );
        assert!(description.contains("Try Vulkan"));
        assert!(description.contains("Use CPU"));
        assert_eq!(free, 5917);
    }
    #[test]
    fn memory_and_driver_failures_are_not_positive_recommendations() {
        let (text, free) = summarize(
            Host::default(),
            "NVIDIA Unknown, 4000, 6400, [N/A], 550.1",
            false,
        );
        assert_eq!(free, 0);
        assert!(!text.contains("CUDA candidate"));
        assert!(gpu("driver error").is_none());
        assert!(gpu("NVIDIA, 12000, 4000, 12.0, 570.1").is_some_and(|g| g.cap == Some((12, 0))));
    }
    #[test]
    fn never_advertise_a_second_cards_memory_for_the_default_device() {
        let fast = "NVIDIA RTX 4090, 24576, 20000, 8.9, 570.1";
        let (text, free) = summarize(Host::default(), fast, false);
        assert!(text.contains("CUDA candidate"));
        assert_eq!(free, 20000);
        let (text, free) = summarize(
            Host::default(),
            &format!("GTX 1070, 8192, 5917, 6.1, 570.1\n{fast}"),
            false,
        );
        assert!(!text.contains("CUDA candidate"));
        assert_eq!(free, 0);
        let (text, free) = summarize(Host::default(), &format!("N/A\n{fast}"), false);
        assert!(!text.contains("CUDA candidate"));
        assert_eq!(free, 0);
        let (text, _) = summarize(Host::default(), "", true);
        assert!(text.contains("Metal"));
    }
}
