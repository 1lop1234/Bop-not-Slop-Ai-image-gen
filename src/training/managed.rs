//! App-specific trainer. Pin both transport and executable digests in the studio.
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tempfile::NamedTempFile;

const BASE: &str = "https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/658fd098e6e948bfbbe8b416cd96c4d1b3cef92b/v0.2.0";

#[derive(Clone, Copy)]
struct Artifact {
    asset: &'static str,
    packed: u64,
    sha: &'static str,
    bytes: u64,
    executable: &'static str,
}

const WINDOWS: Artifact = Artifact {
    asset: "BopTrainer-Windows-x64.exe.gz",
    packed: 28335990,
    sha: "587cb54146b2d790aba1fc57bc04eb84f0ef773dcfb4c93b1f83eb065d54b52f",
    bytes: 73690112,
    executable: "73c85b12b2c3a11995bc4b5a4572ff136c7beb5ba2ec51d477c146a951b064e3",
};
const LINUX: Artifact = Artifact {
    asset: "BopTrainer-Linux-x64.gz",
    packed: 20262517,
    sha: "04b8b86c34f2516edff27b087764fc4141edb750f87d9803e7e4c468c11ca1a4",
    bytes: 53367416,
    executable: "93ddb4e4f2f0d7fc00881faf7794afa5ea5c809e80ac80ad9da2f4bb6538ec17",
};
const BUILD: Option<Artifact> = if cfg!(all(windows, target_arch = "x86_64")) {
    Some(WINDOWS)
} else if cfg!(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
)) {
    Some(LINUX)
} else {
    None
};

/// Upgrade only the exact CPU worker location used by the previous installer.
/// Keep it available for rollback and respect manual engine selections.
pub fn previous_managed(root: &Path, path: &Path) -> bool {
    let Some(build) = BUILD else {
        return false;
    };
    let previous = if build.asset == WINDOWS.asset {
        "trainer-b40237c8c41cc14a/bop-trainer.exe"
    } else {
        "trainer-ed7066ddcfc9c427/bop-trainer"
    };
    path == root.join("engines").join(previous)
}

pub const INFO: &str = match BUILD {
    Some(a) if a.packed == WINDOWS.packed => "BNO trainer v2 · CPU · 28.3 MB",
    Some(_) => "BNO trainer v2 · CPU · 20.3 MB",
    None => "",
};

fn transfer(
    mut source: impl Read,
    mut dest: impl Write,
    expected: u64,
    digest: &str,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64),
) -> Result<()> {
    let mut sha = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut done = 0;
    loop {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let n = source.read(&mut buf)?;
        if n == 0 {
            break;
        }
        done += n as u64;
        ensure!(done <= expected, "Unexpected trainer size");
        sha.update(&buf[..n]);
        dest.write_all(&buf[..n])?;
        progress(done);
    }
    ensure!(
        done == expected && format!("{:x}", sha.finalize()) == digest,
        "Trainer verification failed. Retry in Queue."
    );
    Ok(())
}

fn unpack(archive: impl Read, dir: &Path, build: Artifact, cancel: &AtomicBool) -> Result<PathBuf> {
    let mut file = NamedTempFile::new_in(dir)?;
    transfer(
        GzDecoder::new(archive),
        &mut file,
        build.bytes,
        build.executable,
        cancel,
        |_| {},
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file()
            .set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    file.as_file().sync_all()?;
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let path = dir.join(format!("bop-trainer-v2{}", std::env::consts::EXE_SUFFIX));
    file.persist_noclobber(&path)?;
    Ok(path)
}

pub fn install(
    root: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    let b = BUILD.context("No managed trainer for this platform.")?;
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let dir = root.join(format!("trainer-{}", &b.executable[..16]));
    fs::create_dir_all(&dir)?;
    let old = dir.join(format!("bop-trainer-v2{}", std::env::consts::EXE_SUFFIX));
    if old.try_exists()? {
        ensure!(
            old.symlink_metadata()?.is_file(),
            "Trainer path is occupied"
        );
        transfer(
            File::open(&old)?,
            std::io::sink(),
            b.bytes,
            b.executable,
            cancel,
            |n| progress(n, b.bytes),
        )?;
        return Ok(old);
    }
    ensure!(
        fs2::available_space(&dir)? > b.bytes + b.packed,
        "Free some space for the trainer and retry."
    );
    let response = reqwest::blocking::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(concat!("BopNotSlop/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(600))
        .build()?
        .get(format!("{BASE}/{}", b.asset))
        .send()?
        .error_for_status()?;
    ensure!(
        response.status() == reqwest::StatusCode::OK,
        "Expected a direct trainer download."
    );
    let mut packed = tempfile::tempfile_in(&dir)?;
    transfer(response, &mut packed, b.packed, b.sha, cancel, |n| {
        progress(n, b.packed + 1)
    })?;
    packed.rewind()?;
    let path = unpack(packed, &dir, b, cancel)?;
    progress(b.packed + 1, b.packed + 1);
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_worker_does_not_become_executable() -> Result<()> {
        use flate2::{Compression, write::GzEncoder};
        let dir = tempfile::tempdir()?;
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(b"wrong")?;
        let buf = gz.finish()?;
        let fake = Artifact {
            bytes: 5,
            ..WINDOWS
        };
        assert!(unpack(&buf[..], dir.path(), fake, &AtomicBool::new(false)).is_err());
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        for (length, canceled) in [(4, false), (5, false), (6, false), (5, true)] {
            assert!(
                transfer(
                    &b"wrong"[..],
                    std::io::sink(),
                    length,
                    fake.sha,
                    &AtomicBool::new(canceled),
                    |_| {}
                )
                .is_err()
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "Download and verify the published CPU trainer, then reuse it offline"]
    fn live_trainer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cancel = AtomicBool::new(false);
        let path = install(dir.path(), &cancel, |_, _| {})?;
        assert_eq!(path, install(dir.path(), &cancel, |_, _| {})?);
        let result =
            crate::runtime::hidden(std::process::Command::new(&path).arg("--version")).output()?;
        ensure!(result.status.success(), "Trainer launch failed");
        assert!(String::from_utf8_lossy(&result.stdout).contains("7.21.0"));
        Ok(())
    }
}
