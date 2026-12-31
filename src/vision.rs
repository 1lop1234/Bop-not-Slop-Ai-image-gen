//! Offline, opt-in SmolVLM captioning. Keep the downloaded archive as the
//! trust anchor, and extract only the native captioner into a fresh directory.
use crate::{
    tagger::{self, FileSpec, check, transfer},
    training::Goal,
};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

pub const MODEL_CARD: &str = "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/tree/72e986006ef53e37cdd3f6d4241c90b0f01df376";
pub const ENGINE_PAGE: &str = "https://github.com/ggml-org/llama.cpp/releases/tag/b13845";
const ENGINE: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13845";
const MODELS: &str = "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/72e986006ef53e37cdd3f6d4241c90b0f01df376";
const UNIX: FileSpec = FileSpec(
    "llama-b13845-bin-ubuntu-x64.tar.gz",
    24920012,
    "b23d74993c4350a82c9b9923339d454c9fa0d7013377c8fc67886dfa5fcd1f7c",
);
const WINDOWS: FileSpec = FileSpec(
    "llama-b13845-bin-win-cpu-x64.zip",
    27839576,
    "c0dda43b0466599cece3de2c43d17f56e6773ab7a4528bc10aa2741c99c3d132",
);
const MODEL: FileSpec = FileSpec(
    "SmolVLM-500M-Instruct-Q8_0.gguf",
    436806912,
    "9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4",
);
const PROJ: FileSpec = FileSpec(
    "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf",
    108783360,
    "d1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150",
);
const PACKAGE: FileSpec = if cfg!(windows) { WINDOWS } else { UNIX };
const FILES: [FileSpec; 3] = [PACKAGE, PROJ, MODEL];
const SIZE: u64 = PACKAGE.1 + PROJ.1 + MODEL.1;
pub const DOWNLOAD_MB: u64 = SIZE.div_ceil(1_000_000);

fn folder(root: &Path) -> PathBuf {
    root.join("engines/smolvlm-72e9860-b13845")
}
pub fn installed(root: &Path) -> bool {
    tagger::SUPPORTED
        && FILES.iter().all(|s| {
            folder(root)
                .join(s.0)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() == s.1)
        })
}
pub fn install(
    root: &Path,
    cancel: &AtomicBool,
    mut report: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    ensure!(
        tagger::SUPPORTED,
        "SmolVLM requires Windows x64 or Linux glibc x64."
    );
    let dir = folder(root);
    fs::create_dir_all(&dir)?;
    ensure!(
        dir.symlink_metadata()?.is_dir(),
        "Choose a regular model directory."
    );
    let client = reqwest::blocking::Client::builder()
        .user_agent("BNO/0.2")
        .https_only(true)
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(1800))
        .build()?;
    let mut done = 0;
    for s in FILES {
        let path = dir.join(s.0);
        if path.try_exists()? {
            check(&dir, s, cancel)?;
        } else {
            ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
            ensure!(
                fs2::available_space(&dir)? > s.1 + 128 * 1024 * 1024,
                "Free up space for local vision captions."
            );
            let host = if s.0 == PACKAGE.0 { ENGINE } else { MODELS };
            let body = client
                .get(format!("{host}/{}", s.0))
                .send()
                .and_then(|r| r.error_for_status())
                .map_err(|e| e.without_url())?;
            let mut output = tempfile::NamedTempFile::new_in(&dir)?;
            transfer(body, &mut output, s, cancel, |n| report(done + n, SIZE))?;
            output.as_file().sync_all()?;
            output.persist_noclobber(path)?;
        }
        done += s.1;
        report(done, SIZE);
    }
    Ok(dir.join(MODEL.0))
}

fn write_member(dest: &Path, mut bytes: impl Read) -> Result<()> {
    let mut f = File::create_new(dest)?;
    std::io::copy(&mut bytes, &mut f)?;
    Ok(())
}

fn unpack(mut package: File, spec: FileSpec, dir: &Path, cancel: &AtomicBool) -> Result<PathBuf> {
    transfer(&mut package, std::io::sink(), spec, cancel, |_| {})?;
    package.rewind()?;
    let windows = spec.0 == WINDOWS.0;
    let exe = dir.join(if windows {
        "llama-mtmd-cli.exe"
    } else {
        "llama-mtmd-cli"
    });
    if windows {
        let mut zip = zip::ZipArchive::new(package)?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            let n = entry.name();
            if n.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
                && (matches!(
                    n,
                    "llama-mtmd-cli.exe"
                        | "ggml-base.dll"
                        | "ggml.dll"
                        | "llama-common.dll"
                        | "llama.dll"
                        | "mtmd.dll"
                        | "libomp.dll"
                        | "LICENSE-LLVM-OpenMP"
                ) || (n.starts_with("ggml-cpu-") && n.ends_with(".dll")))
            {
                write_member(&dir.join(n), &mut entry)?;
            }
        }
    } else {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(package));
        for entry in tar.entries()? {
            let mut entry = entry?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let name = entry.path()?.into_owned();
            let Some(n) = name.to_str().and_then(|s| s.strip_prefix("llama-b13845/")) else {
                continue;
            };
            let short = match n {
                "libggml.so.1.3.0" => "libggml.so.1",
                "libggml-base.so.1.3.0" => "libggml-base.so.1",
                "libllama-common.so.1.2.0" => "libllama-common.so.1",
                "libllama.so.1.2.0" => "libllama.so.1",
                "libmtmd.so.1.2.0" => "libmtmd.so.1",
                "llama-mtmd-cli" => n,
                n if n.starts_with("libggml-cpu-")
                    && n.ends_with(".so")
                    && !n.contains(['/', '\\']) =>
                {
                    n
                }
                _ => continue,
            };
            write_member(&dir.join(short), &mut entry)?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o700))?;
        }
    }
    ensure!(exe.is_file(), "Captioning executable absent from release.");
    Ok(exe)
}

pub struct Vision {
    _native: tempfile::TempDir,
    exe: PathBuf,
    model: PathBuf,
    proj: PathBuf,
}
pub fn prompt(goal: Goal) -> &'static str {
    match goal {
        Goal::Character => {
            "Describe the subject's action, pose, clothing, background and camera framing in one short caption. Omit names and permanent features."
        }
        Goal::Style => {
            "Describe the visible subjects, objects, actions and setting in one short caption. Omit artistic style and rendering techniques."
        }
        Goal::Object => {
            "Describe the main object's angle, position, surroundings, lighting and interactions in one short caption. Omit brand names."
        }
        Goal::Concept => {
            "Describe who and what is visible, their relative positions and the surrounding scene in one short caption. Do not infer hidden motives."
        }
    }
}
impl Vision {
    pub fn open(root: &Path, cancel: &AtomicBool) -> Result<Self> {
        let dir = std::path::absolute(folder(root))?;
        for s in [MODEL, PROJ] {
            check(&dir, s, cancel)?;
        }
        let work = tempfile::Builder::new()
            .prefix(".vision-")
            .tempdir_in(&dir)?;
        let package = dir.join(PACKAGE.0);
        ensure!(
            package.symlink_metadata()?.is_file(),
            "Expected captioner archive"
        );
        let exe = unpack(File::open(package)?, PACKAGE, work.path(), cancel)?;
        Ok(Self {
            exe,
            model: dir.join(MODEL.0),
            proj: dir.join(PROJ.0),
            _native: work,
        })
    }

    pub fn describe(&self, path: &Path, goal: Goal, cancel: &AtomicBool) -> Result<String> {
        use image::{ImageDecoder, ImageReader};
        ensure!(
            path.symlink_metadata()?.is_file(),
            "Use a regular source file."
        );
        let mut src = ImageReader::open(path)?.with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(256 * 1024 * 1024);
        src.limits(limits);
        let mut decoder = src.into_decoder()?;
        let (w, h) = decoder.dimensions();
        ensure!(
            u64::from(w) * u64::from(h) <= 48_000_000,
            "Image exceeds 48 megapixels."
        );
        let orientation = decoder.orientation()?;
        let mut frame = image::DynamicImage::from_decoder(decoder)?;
        frame.apply_orientation(orientation);
        let mut temp = tempfile::Builder::new()
            .suffix(".png")
            .tempfile_in(self._native.path())?;
        frame
            .thumbnail(768, 768)
            .to_rgb8()
            .write_to(&mut temp, image::ImageFormat::Png)?;
        temp.flush()?;
        drop(frame);
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get().saturating_sub(1).clamp(1, 6));
        let mut cmd = Command::new(&self.exe);
        cmd.current_dir(self._native.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .arg("-m")
            .arg(&self.model)
            .arg("--mmproj")
            .arg(&self.proj)
            .arg("--image")
            .arg(temp.path())
            .args([
                "--offline",
                "--temp",
                "0",
                "-n",
                "96",
                "-c",
                "4096",
                "-t",
                &threads.to_string(),
                "-p",
                prompt(goal),
            ]);
        for (key, _) in std::env::vars_os() {
            if ["LLAMA_", "GGML_"]
                .iter()
                .any(|prefix| key.to_string_lossy().starts_with(prefix))
            {
                cmd.env_remove(key);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let mut child = cmd.spawn().context("Could not start the local captioner")?;
        let stdout = child.stdout.take().context("Missing caption stream")?;
        let output = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stdout.take(16_385).read_to_end(&mut bytes)?;
            std::io::Result::Ok(bytes)
        });
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if cancel.load(Ordering::Relaxed) || started.elapsed() > Duration::from_secs(150) {
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!("Captioning canceled or timed out.");
            }
            std::thread::sleep(Duration::from_millis(30));
        };
        ensure!(
            status.success(),
            "Vision engine failed. Check CPU compatibility and memory."
        );
        let raw = output
            .join()
            .map_err(|_| anyhow::anyhow!("Could not read caption"))??;
        ensure!(raw.len() <= 16_384, "Caption output too large");
        let text = std::str::from_utf8(&raw)?
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        ensure!(valid_text(&text), "No usable vision caption");
        Ok(text)
    }
}

pub fn valid_text(t: &str) -> bool {
    !t.trim().is_empty() && t.len() <= 4096 && !t.chars().any(char::is_control)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn goal_prompts_and_output_limits() {
        for (i, g) in Goal::ALL.iter().enumerate() {
            for h in Goal::ALL.iter().skip(i + 1) {
                assert_ne!(prompt(*g), prompt(*h));
            }
        }
        assert!(!valid_text("\x1b[31m"));
        assert!(!valid_text(&"x".repeat(4097)));
        assert!(valid_text("A red bicycle against a tree."));
    }
    #[test]
    fn rejects_tampered_worker_before_extracting() -> Result<()> {
        let d = tempfile::tempdir()?;
        assert!(
            unpack(
                tempfile::tempfile()?,
                PACKAGE,
                d.path(),
                &AtomicBool::new(false)
            )
            .is_err()
        );
        assert_eq!(d.path().read_dir()?.count(), 0);
        Ok(())
    }
    #[test]
    #[ignore = "requires both pinned archives and model files in BNO_VISION_ROOT"]
    fn real_caption() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("BNO_VISION_ROOT").context("BNO_VISION_ROOT")?);
        let flag = AtomicBool::new(false);
        let win = tempfile::tempdir()?;
        let windows = unpack(
            File::open(folder(&root).join(WINDOWS.0))?,
            WINDOWS,
            win.path(),
            &flag,
        )?;
        assert!(windows.is_file() && win.path().join("mtmd.dll").is_file());
        let session = Vision::open(&root, &flag)?;
        let image = root.join("sample.png");
        let caption = session.describe(&image, Goal::Style, &flag)?;
        eprintln!("Caption: {caption}");
        assert!(valid_text(&caption));
        Ok(())
    }
}
