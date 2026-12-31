//! Release metadata from vulogov/plakat v7.21.0. Pin both size and SHA-256.
//! Only the named executable is extracted; the bundled art is unrelated to training.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tempfile::NamedTempFile;

pub const VERSION: &str = "7.21.0";

#[derive(Clone, Copy)]
struct Build {
    target: &'static str,
    info: &'static str,
    size: u64,
    digest: &'static str,
}

const APPLE: Build = Build {
    target: "aarch64-apple-darwin",
    info: "Plakat 7.21.0 · Apple Silicon Metal · 28 MB",
    size: 28_049_099,
    digest: "317cb024eaf26d0870568ce92ae6be2092e219423a72405417f92c4ef0a093a5",
};
const CUDA: Build = Build {
    target: "x86_64-unknown-linux-gnu-cuda",
    info: "Plakat 7.21.0 · Linux x64 CUDA 12.4 · 34 MB",
    size: 33_538_393,
    digest: "0af20c60cf857066485f21fe19277d546716dfe6a6c4c0510c1de9cd45ac7412",
};

const X64_LINUX: bool = cfg!(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
));
// The upstream CPU builds hardcode BF16, which fails at the first
// matmul on Candle 0.10.2. Use the bundled FP32 CPU worker instead.
const DEFAULT: Option<Build> = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    Some(APPLE)
} else {
    None
};

pub const ENGINE_INFO: &str = match DEFAULT {
    Some(build) => build.info,
    None => super::managed::INFO,
};
pub const CUDA_ENGINE_INFO: &str = if X64_LINUX { CUDA.info } else { "" };

pub fn install_engine(
    root: &Path,
    cancel: &AtomicBool,
    progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    if DEFAULT.is_none() {
        return super::managed::install(root, cancel, progress);
    }
    install(
        DEFAULT.context("Use the packaged Bop trainer or a GPU build of Plakat 7.21.0.")?,
        root,
        cancel,
        progress,
    )
}

pub fn install_cuda_engine(
    root: &Path,
    cancel: &AtomicBool,
    progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    ensure!(
        X64_LINUX,
        "A CUDA trainer download is only available for Linux x64 with glibc."
    );
    install(CUDA, root, cancel, progress)
}

fn install(
    build: Build,
    root: &Path,
    cancel: &AtomicBool,
    progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let url = format!(
        "https://github.com/vulogov/plakat/releases/download/v{VERSION}/plakat-v{VERSION}-{}.tar.gz",
        build.target
    );
    let response = reqwest::blocking::Client::builder()
        .https_only(true)
        .user_agent("BopNotSlop/0.1")
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(300))
        .build()?
        .get(url)
        .send()?
        .error_for_status()?;
    install_from(response, build, root, cancel, progress)
}

fn install_from(
    mut source: impl Read,
    build: Build,
    root: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    fs::create_dir_all(root)?;
    let mut archive = tempfile::tempfile_in(root)?;
    let mut hash = Sha256::new();
    let mut buf = [0; 64 * 1024];
    let mut received = 0;
    loop {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let n = source.read(&mut buf)?;
        if n == 0 {
            break;
        }
        received += n as u64;
        ensure!(
            received <= build.size,
            "Trainer download is larger than expected."
        );
        hash.update(&buf[..n]);
        archive.write_all(&buf[..n])?;
        progress(received, build.size);
    }
    ensure!(
        received == build.size && format!("{:x}", hash.finalize()) == build.digest,
        "Trainer download did not match its release checksum."
    );
    archive.rewind()?;
    let mut staged = NamedTempFile::new_in(root)?;
    let folder = format!("plakat-v{VERSION}-{}", build.target);
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(archive));
    let path = Path::new(&folder).join("plakat");
    let mut found = false;
    for entry in tar.entries()? {
        let mut entry = entry?;
        if entry.path()?.as_ref() == path && entry.header().entry_type().is_file() {
            extract(&mut entry, staged.as_file_mut(), cancel)?;
            found = true;
            break;
        }
    }
    ensure!(found, "Missing trainer executable.");

    staged.as_file().sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staged
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    let target = root.join(folder);
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    if target.try_exists()? {
        // Reinstall is idempotent but never replace a different executable.
        ensure!(
            target.symlink_metadata()?.is_file(),
            "Trainer location is occupied."
        );
        let mut existing = File::open(&target)?;
        ensure!(
            existing.metadata()?.len() == staged.as_file().metadata()?.len(),
            "Trainer location is occupied."
        );
        staged.rewind()?;
        let mut other = [0; 64 * 1024];
        loop {
            let n = staged.read(&mut buf)?;
            if n == 0 {
                break;
            }
            existing.read_exact(&mut other[..n])?;
            ensure!(
                buf[..n] == other[..n],
                "Existing trainer differs. Choose another location."
            );
        }
    } else {
        staged.persist_noclobber(&target)?;
    }
    Ok(target)
}

fn extract(input: impl Read, target: &mut File, cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    const MAX: u64 = 128 * 1024 * 1024;
    let len = std::io::copy(&mut input.take(MAX + 1), target)?;
    ensure!(
        (1..=MAX).contains(&len),
        "Unexpected trainer executable size."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrupt_or_canceled_installs_leave_no_trainer() {
        let d = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let fake = Build { size: 8, ..CUDA };
        for data in ["short", "bad hash", "oversized"] {
            assert!(install_from(data.as_bytes(), fake, d.path(), &cancel, |_, _| {}).is_err());
        }
        cancel.store(true, Ordering::Relaxed);
        assert!(install_engine(d.path(), &cancel, |_, _| {}).is_err());
        assert_eq!(fs::read_dir(d.path()).unwrap().count(), 0);
    }

    #[test]
    #[ignore = "downloads a pinned official Plakat release"]
    fn actual_installer() {
        let d = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let path = install(CUDA, d.path(), &cancel, |_, _| {}).unwrap();
        let mut magic = [0; 4];
        File::open(path).unwrap().read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"\x7fELF");
    }
}
