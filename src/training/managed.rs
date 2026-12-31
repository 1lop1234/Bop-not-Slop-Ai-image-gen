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

const BASE: &str = "https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/65a8756144a0356f23191f631b494503b87124b4/v0.1.1";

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
    packed: 39966721,
    sha: "e8314f2bd10f7c853efd0f788bcb9101e8c248091e53bef63851cbbb983bc678",
    bytes: 138984448,
    executable: "b40237c8c41cc14a086294d32b0aef0f400f5e0719bd7e483200e564b97c8c80",
};
const LINUX: Artifact = Artifact {
    asset: "BopTrainer-Linux-x64.gz",
    packed: 28141413,
    sha: "f50f4b27c3ca171e08dc925440548ea71b8e77eae92cd690f079ba02f330daa6",
    bytes: 104027920,
    executable: "ed7066ddcfc9c427539e37599410a6e83ca0166005583b7bc531562d53b2db59",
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

pub const INFO: &str = match BUILD {
    Some(a) if a.packed == WINDOWS.packed => "Bop trainer · CPU · 40 MB",
    Some(_) => "Bop trainer · CPU · 28 MB",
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
    let path = dir.join(format!("bop-trainer{}", std::env::consts::EXE_SUFFIX));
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
    let old = dir.join(format!("bop-trainer{}", std::env::consts::EXE_SUFFIX));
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
