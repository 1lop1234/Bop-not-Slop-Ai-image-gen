//! Choose a small renderer for the first run and leave manual choices untouched.
use crate::{
    generation::{self, Engine},
    runtime::{Task, Workers, hidden},
    training,
};
use anyhow::{Context, Result, ensure};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

pub fn plan(workers: &Workers) -> Vec<Task> {
    let mut jobs = vec![];
    if workers.renderer.as_os_str().is_empty() && !generation::engines().is_empty() {
        jobs.push(Task::AutoRenderer);
    }
    if workers.trainer.as_os_str().is_empty() && !training::ENGINE_INFO.is_empty() {
        jobs.push(Task::AutoTrainer);
    }
    jobs
}

fn vulkan_candidate() -> bool {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .is_some_and(|root| root.join("System32/vulkan-1.dll").is_file())
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::read_dir("/dev/dri").is_ok_and(|entries| {
            entries
                .flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with("renderD"))
        })
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        false
    }
}
fn probe(exe: &Path, cancel: &AtomicBool) -> Result<String> {
    let mut output = tempfile::tempfile()?;
    let mut child = hidden(Command::new(exe).arg("--list-devices"))
        .current_dir(exe.parent().context("Engine directory missing")?)
        .stdin(Stdio::null())
        .stdout(Stdio::from(output.try_clone()?))
        .stderr(Stdio::null())
        .spawn()?;
    let start = Instant::now();
    let status = loop {
        if let Some(done) = child.try_wait()? {
            break done;
        }
        if cancel.load(Ordering::Relaxed) || start.elapsed() > Duration::from_secs(12) {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("Device check stopped");
        }
        thread::sleep(Duration::from_millis(40));
    };
    ensure!(status.success(), "Engine device check failed");
    use std::io::{Read, Seek};
    output.rewind()?;
    let mut s = String::new();
    output.take(64 * 1024).read_to_string(&mut s)?;
    ensure!(
        !s.trim().is_empty(),
        "The engine did not report any devices"
    );
    Ok(s)
}

fn has_vulkan(text: &str) -> bool {
    text.lines().any(|line| {
        let l = line.trim().to_ascii_lowercase();
        l.starts_with("vulkan") && !l.contains("llvmpipe") && !l.contains("swiftshader")
    })
}

fn choose(engines: Vec<Engine>, vulkan: bool) -> Vec<Engine> {
    engines
        .into_iter()
        .filter(|e| {
            e.name.starts_with("CPU")
                || e.name.starts_with("Metal")
                || (vulkan && e.name.starts_with("Vulkan"))
        })
        .collect()
}

pub fn install_renderer(
    root: &Path,
    cancel: &AtomicBool,
    mut report: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    let mut failure = None;
    for engine in choose(generation::engines(), vulkan_candidate()) {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let mut install = || -> Result<PathBuf> {
            let path = generation::install_engine(&engine, root, cancel, &mut report)?;
            let devices = probe(&path, cancel)?;
            if engine.name.starts_with("Vulkan") {
                ensure!(has_vulkan(&devices), "No usable Vulkan device found");
            }
            Ok(path)
        };
        match install() {
            Ok(path) => return Ok(path),
            Err(e) => failure = Some(e),
        }
    }
    Err(failure.unwrap_or_else(|| {
        anyhow::anyhow!("No automatic renderer on this platform. Choose a local renderer in Setup.")
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_user_choices() {
        let mut workers = Workers {
            renderer: "custom/sd-cli".into(),
            trainer: "custom/trainer".into(),
        };
        assert!(plan(&workers).is_empty());
        workers.renderer.clear();
        let jobs = plan(&workers);
        assert!(jobs.iter().all(|j| matches!(j, Task::AutoRenderer)));
        if !generation::engines().is_empty() {
            assert_eq!(jobs.len(), 1);
        }
    }
    #[test]
    fn avoids_large_cuda_and_software_vulkan_by_default() {
        assert!(!has_vulkan("CPU\tIntel\nVulkan0\tllvmpipe"));
        assert!(has_vulkan("Vulkan0\tAMD Radeon\nCPU\tAMD"));
        for e in choose(generation::engines(), false) {
            assert!(e.name.starts_with("CPU") || e.name.starts_with("Metal"));
        }
        assert!(
            choose(generation::engines(), true)
                .iter()
                .all(|e| !e.name.starts_with("CUDA"))
        );
    }
    #[test]
    #[ignore = "Downloads the default native renderer and checks the actual device probe"]
    fn live_render_setup() -> Result<()> {
        let d = tempfile::tempdir()?;
        let path = install_renderer(d.path(), &AtomicBool::new(false), |_, _| {})?;
        assert!(path.is_file());
        Ok(())
    }
}
