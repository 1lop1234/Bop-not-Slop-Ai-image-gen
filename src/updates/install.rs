//! Updates come only from the project's versioned distribution branch. Never
//! follow a download URL from workspace state or from a release description.
use super::{CURRENT, check, parse_tag};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    time::Duration,
};
use tempfile::{Builder, TempPath};

const DIST: &str = "https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads";
const LIMIT: u64 = 128 * 1024 * 1024;
const MANIFEST_LIMIT: u64 = 64 * 1024;
pub const SUPPORTED: bool = cfg!(all(
    target_arch = "x86_64",
    any(windows, target_os = "linux")
));
const FILENAME: &str = if cfg!(windows) {
    "BopNotSlop.exe"
} else {
    "BopNotSlop-Linux-x64"
};

#[derive(Default)]
pub struct Progress {
    pub cancel: AtomicBool,
    pub bytes: AtomicU64,
    pub total: AtomicU64,
}

impl Progress {
    fn check(&self) -> Result<()> {
        ensure!(!self.cancel.load(Relaxed), "Update canceled.");
        Ok(())
    }
}

pub struct Prepared {
    target: PathBuf,
    staged: TempPath,
    expected: String,
    old_digest: String,
}

fn checksum(input: impl Read) -> Result<String> {
    let mut body = String::new();
    input.take(MANIFEST_LIMIT + 1).read_to_string(&mut body)?;
    ensure!(
        body.len() as u64 <= MANIFEST_LIMIT,
        "Update manifest is too large."
    );
    let mut selected = body.lines().filter_map(|line| {
        let mut fields = line.split_whitespace();
        let hash = fields.next()?;
        (fields.next()? == FILENAME && fields.next().is_none()).then_some(hash)
    });
    let hash = selected.next().context("No checksum for this platform.")?;
    ensure!(
        selected.next().is_none()
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid or duplicate checksum."
    );
    Ok(hash.to_ascii_lowercase())
}

fn digest(path: &Path) -> Result<String> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "Expected a regular executable."
    );
    let mut sha = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

fn stage(
    target: &Path,
    mut input: impl Read,
    expected: String,
    progress: &Progress,
) -> Result<Prepared> {
    let parent = target.parent().context("Missing application folder.")?;
    let old_digest = digest(target)?;
    let mut file = Builder::new()
        .prefix(".bno-update-")
        .tempfile_in(parent)
        .context("Cannot write here. Move BNO to a writable folder and retry.")?;
    let mut sha = Sha256::new();
    let mut buffer = [0; 65536];
    let mut count = 0;
    loop {
        progress.check()?;
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        count += n as u64;
        ensure!(count <= LIMIT, "Unexpected update size.");
        sha.update(&buffer[..n]);
        file.write_all(&buffer[..n])?;
        progress.bytes.store(count, Relaxed);
    }
    let total = progress.total.load(Relaxed);
    ensure!(
        count > 0 && (total == 0 || count == total) && format!("{:x}", sha.finalize()) == expected,
        "Download verification failed. The current version is unchanged."
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = target.metadata()?.permissions().mode() & 0o755;
        file.as_file()
            .set_permissions(fs::Permissions::from_mode(mode))?;
    }
    file.as_file().sync_all()?;
    progress.check()?;
    Ok(Prepared {
        target: target.to_owned(),
        staged: file.into_temp_path(),
        expected,
        old_digest,
    })
}

fn fetch(version: &semver::Version, target: &Path, progress: &Progress) -> Result<Prepared> {
    ensure!(
        version.pre.is_empty() && version.build.is_empty(),
        "Expected a stable version."
    );
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("BopNotSlop/", env!("CARGO_PKG_VERSION")))
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(180))
        .build()?;
    let get = |file: &str| -> Result<_> {
        progress.check()?;
        let response = client
            .get(format!("{DIST}/v{version}/{file}"))
            .send()?
            .error_for_status()?;
        ensure!(
            response.status() == reqwest::StatusCode::OK,
            "Unexpected download response."
        );
        Ok(response)
    };
    let hash = checksum(get("SHA256SUMS.txt")?)?;
    let response = get(FILENAME)?;
    let total = response.content_length().unwrap_or(0);
    ensure!(total <= LIMIT, "Unexpected update size.");
    progress.total.store(total, Relaxed);
    stage(target, response, hash, progress)
}

pub fn prepare(tag: &str, progress: &Progress) -> Result<Prepared> {
    ensure!(SUPPORTED, "No automatic update for this platform.");
    let version = parse_tag(tag)?;
    ensure!(
        version
            .cmp_precedence(&semver::Version::parse(CURRENT)?)
            .is_gt(),
        "Update is not newer."
    );
    progress.check()?;
    ensure!(
        check()? == version.to_string(),
        "Release changed. Check for updates again."
    );
    fetch(&version, &std::env::current_exe()?, progress)
}

impl Prepared {
    /// Called after the UI, worker processes and workspace lock have closed.
    pub fn restart(self) -> Result<()> {
        self.swap(|path| {
            crate::runtime::hidden(&mut Command::new(path)).spawn()?;
            Ok(())
        })
    }

    fn swap(self, launch: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        let Self {
            target,
            staged,
            expected,
            old_digest,
        } = self;
        ensure!(
            digest(&target)? == old_digest && digest(&staged)? == expected,
            "Files changed during the update. Reopen BNO and retry."
        );
        let parent = target.parent().context("Missing application folder.")?;
        let dir = Builder::new()
            .prefix(&format!("BNO-previous-{CURRENT}-"))
            .tempdir_in(parent)?;
        let backup = dir
            .path()
            .join(target.file_name().context("Missing application name.")?);
        // Windows permits renaming a running image, but cannot overwrite it.
        // On Unix keep the old inode and replace the path in one rename.
        #[cfg(windows)]
        fs::rename(&target, &backup)
            .context("Could not move the running app. Reopen BNO and retry.")?;
        #[cfg(not(windows))]
        fs::hard_link(&target, &backup).context("Could not back up BNO. Original unchanged.")?;
        let _keep = dir.keep();
        #[cfg(windows)]
        let result = staged.persist_noclobber(&target);
        #[cfg(not(windows))]
        let result = staged.persist(&target);
        if let Err(error) = result {
            #[cfg(windows)]
            if !target.exists() {
                fs::rename(&backup, &target)
                    .with_context(|| format!("Open the previous copy at {}", backup.display()))?;
            }
            anyhow::bail!(
                "Could not install the update. Previous copy at {}. {error}",
                backup.display()
            );
        }
        if let Err(error) = launch(&target) {
            fs::rename(&backup, &target).with_context(|| {
                format!(
                    "Could not restart. Open the previous copy at {}",
                    backup.display()
                )
            })?;
            anyhow::bail!("Could not start the update. Previous version restored. {error}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn exact_manifest_entry_required() -> Result<()> {
        let sha = hash(b"binary");
        let line = format!("{sha}  {FILENAME}\n");
        assert_eq!(checksum(line.as_bytes())?, sha);
        for bad in [
            line.repeat(2),
            format!("{sha}  ../{FILENAME}"),
            format!("NO  {FILENAME}"),
            format!("{}{}", " ".repeat(65537), line),
        ] {
            assert!(checksum(bad.as_bytes()).is_err());
        }
        Ok(())
    }

    #[test]
    fn cancel_corruption_or_tampering_never_replace_current_app() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let target = tmp.path().join(FILENAME);
        fs::write(&target, b"old")?;
        let progress = Progress::default();
        assert!(stage(&target, &b"partial"[..], hash(b"new"), &progress).is_err());
        progress.cancel.store(true, Relaxed);
        assert!(stage(&target, &b"new"[..], hash(b"new"), &progress).is_err());
        assert_eq!(fs::read_dir(tmp.path())?.count(), 1);
        let update = stage(&target, &b"new"[..], hash(b"new"), &Progress::default())?;
        fs::write(&update.staged, b"tampered")?;
        assert!(update.swap(|_| panic!()).is_err());
        assert_eq!(fs::read(&target)?, b"old");
        Ok(())
    }

    #[test]
    fn install_and_rollback_if_launch_fails() -> Result<()> {
        for fail in [false, true] {
            let tmp = tempfile::tempdir()?;
            let target = tmp.path().join("my renamed BNO.exe");
            fs::write(&target, b"old")?;
            let update = stage(&target, &b"new"[..], hash(b"new"), &Progress::default())?;
            let result = update.swap(|path| {
                assert_eq!(fs::read(path)?, b"new");
                ensure!(!fail, "simulated launch failure");
                Ok(())
            });
            assert_eq!(result.is_err(), fail);
            assert_eq!(fs::read(&target)?, if fail { b"old" } else { b"new" });
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_replacement_restarts_a_real_executable_and_keeps_backup() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir()?;
        let target = tmp.path().join("BNO fixture");
        fs::copy("/bin/false", &target)?;
        let new = fs::read("/bin/true")?;
        let update = stage(&target, &new[..], hash(&new), &Progress::default())?;
        update.swap(|path| {
            ensure!(Command::new(path).status()?.success(), "Restart failed");
            Ok(())
        })?;
        assert_ne!(target.metadata()?.permissions().mode() & 0o100, 0);
        let backup = fs::read_dir(tmp.path())?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.is_dir())
            .context("Missing backup")?
            .join("BNO fixture");
        assert_eq!(fs::read(backup)?, fs::read("/bin/false")?);
        Ok(())
    }

    #[test]
    #[ignore = "Downloads and verifies public BNO into a temporary folder, never launches it"]
    fn live_verify_only() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let target = tmp.path().join(FILENAME);
        fs::write(&target, b"test original")?;
        let tag = check()?;
        let update = fetch(&parse_tag(&tag)?, &target, &Progress::default())?;
        assert!(update.staged.metadata()?.len() > 1_000_000);
        assert_eq!(fs::read(target)?, b"test original");
        Ok(())
    }
}
