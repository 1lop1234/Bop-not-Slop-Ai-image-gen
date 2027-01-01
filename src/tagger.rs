//! Optional local WD14 captioning. Only load model and runtime files whose
//! hashes match this release. No image data crosses the network.
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use image::{DynamicImage, ImageDecoder, ImageReader, imageops::FilterType};
use ort::session::Session;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

pub const SUPPORTED: bool = cfg!(all(
    target_arch = "x86_64",
    any(
        target_os = "windows",
        all(target_os = "linux", target_env = "gnu")
    )
));
pub const DOWNLOAD_MB: u32 = if cfg!(windows) { 461 } else { 396 };
const HF: &str = "https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2/resolve/4b34d1b07bdd8e95494072648960b8a6adcbc0ff";
const MS: &str = "https://github.com/microsoft/onnxruntime/releases/download/v1.22.0";
#[derive(Copy, Clone)]
pub(crate) struct FileSpec(
    pub(crate) &'static str,
    pub(crate) u64,
    pub(crate) &'static str,
);
const MODEL: FileSpec = FileSpec(
    "model.onnx",
    387820405,
    "71f06ecb7b9df81d8f271da4d43997ea2ed363cdac29aa64fcb256c9631e656a",
);
const LABELS: FileSpec = FileSpec(
    "selected_tags.csv",
    253906,
    "8c8750600db36233a1b274ac88bd46289e588b338218c2e4c62bbc9f2b516368",
);
const PACKAGE: FileSpec = if cfg!(windows) {
    FileSpec(
        "onnxruntime-win-x64-1.22.0.zip",
        72368545,
        "174c616efc0271194488642a72f1a514e01487da4dfe84c49296d66e40ebe0da",
    )
} else {
    FileSpec(
        "onnxruntime-linux-x64-1.22.0.tgz",
        7798730,
        "8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3",
    )
};
const RUNTIME: FileSpec = if cfg!(windows) {
    FileSpec(
        "onnxruntime.dll",
        12418080,
        "579b636403983254346a5c1d80bd28f1519cd1e284cd204f8d4ff41f8d711559",
    )
} else {
    FileSpec(
        "libonnxruntime.so.1.22.0",
        21042416,
        "3da6146e14e7b8aaec625dde11d6114c7457c87a5f93d744897da8781e35c673",
    )
};

fn dir(root: &Path) -> PathBuf {
    root.join("engines/wd14-4b34d1b-ort122")
}
pub fn installed(root: &Path) -> bool {
    [MODEL, LABELS, RUNTIME].iter().all(|s| {
        dir(root)
            .join(s.0)
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() == s.1)
    })
}
pub(crate) fn transfer(
    mut input: impl Read,
    mut output: impl Write,
    s: FileSpec,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64),
) -> Result<()> {
    let mut hash = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut n = 0;
    loop {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let k = input.read(&mut buf)?;
        if k == 0 {
            break;
        }
        n += k as u64;
        ensure!(n <= s.1, "Unexpected {} size", s.0);
        hash.update(&buf[..k]);
        output.write_all(&buf[..k])?;
        progress(n);
    }
    ensure!(
        n == s.1 && format!("{:x}", hash.finalize()) == s.2,
        "{} failed integrity check",
        s.0
    );
    Ok(())
}
pub(crate) fn check(folder: &Path, s: FileSpec, cancel: &AtomicBool) -> Result<()> {
    let path = folder.join(s.0);
    ensure!(
        path.symlink_metadata()?.is_file(),
        "Expected a regular file"
    );
    transfer(File::open(path)?, std::io::sink(), s, cancel, |_| {})
}
fn unpack(file: File, out: &mut File, cancel: &AtomicBool) -> Result<()> {
    if cfg!(windows) {
        let mut zip = zip::ZipArchive::new(file)?;
        transfer(
            zip.by_name("onnxruntime-win-x64-1.22.0/lib/onnxruntime.dll")?,
            out,
            RUNTIME,
            cancel,
            |_| {},
        )
    } else {
        let mut tar = tar::Archive::new(GzDecoder::new(file));
        for entry in tar.entries()? {
            let entry = entry?;
            if entry.path()?.as_ref()
                == Path::new("onnxruntime-linux-x64-1.22.0/lib/libonnxruntime.so.1.22.0")
            {
                return transfer(entry, out, RUNTIME, cancel, |_| {});
            }
        }
        anyhow::bail!("Missing ONNX Runtime")
    }
}
pub(crate) const RUNTIME_BYTES: u64 = PACKAGE.1;

pub(crate) fn install_runtime(
    folder: &Path,
    cancel: &AtomicBool,
    report: impl FnMut(u64, u64),
) -> Result<()> {
    install_files(folder, &[(MS, PACKAGE)], cancel, report)
}

pub fn install(root: &Path, cancel: &AtomicBool, report: impl FnMut(u64, u64)) -> Result<PathBuf> {
    let folder = dir(root);
    install_files(
        &folder,
        &[(MS, PACKAGE), (HF, LABELS), (HF, MODEL)],
        cancel,
        report,
    )?;
    Ok(folder.join(MODEL.0))
}

fn install_files(
    folder: &Path,
    files: &[(&str, FileSpec)],
    cancel: &AtomicBool,
    mut report: impl FnMut(u64, u64),
) -> Result<()> {
    ensure!(
        SUPPORTED,
        "Local ONNX models require Windows x64 or Linux glibc x64."
    );
    fs::create_dir_all(folder)?;
    let client = reqwest::blocking::Client::builder()
        .user_agent("BNO/0.2")
        .https_only(true)
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(1800))
        .build()?;
    let total = files.iter().map(|(_, s)| s.1).sum();
    let mut done = 0;
    for &(host, s) in files {
        let archive = s.0 == PACKAGE.0;
        let target = if archive { RUNTIME } else { s };
        let path = folder.join(target.0);
        if path.try_exists()? {
            check(folder, target, cancel)?;
        } else {
            ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
            ensure!(
                fs2::available_space(folder)? > s.1 + RUNTIME.1,
                "Not enough free space for local ONNX files"
            );
            let body = client
                .get(format!("{host}/{}", s.0))
                .send()
                .and_then(|r| r.error_for_status())
                .map_err(|e| e.without_url())?;
            let mut file = tempfile::NamedTempFile::new_in(folder)?;
            if archive {
                let mut packed = tempfile::tempfile_in(folder)?;
                transfer(body, &mut packed, s, cancel, |n| report(done + n, total))?;
                std::io::Seek::rewind(&mut packed)?;
                unpack(packed, file.as_file_mut(), cancel)?;
            } else {
                transfer(body, &mut file, s, cancel, |n| report(done + n, total))?;
            }
            file.as_file().sync_all()?;
            file.persist_noclobber(path)?;
        }
        done += s.1;
        report(done, total);
    }
    Ok(())
}

pub(crate) fn open_runtime(folder: &Path, cancel: &AtomicBool) -> Result<()> {
    let lib = folder.join(RUNTIME.0);
    ensure!(
        folder.symlink_metadata()?.is_dir() && lib.symlink_metadata()?.is_file(),
        "Select a regular ONNX Runtime installation"
    );
    let lib = lib.canonicalize()?;
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        // Hold the verified file against writes or replacement until ORT has loaded it.
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // FILE_SHARE_READ
    }
    let runtime = options.open(&lib)?;
    transfer(&runtime, std::io::sink(), RUNTIME, cancel, |_| {})?;
    #[cfg(windows)]
    // Avoid resolving dependencies via the user-selected models folder, CWD or PATH.
    // SAFETY: The exact pinned Microsoft DLL was verified above. Restrict its
    // imports to System32 and keep it loaded until ort takes its own reference.
    let _loaded = unsafe {
        use libloading::os::windows as win;
        win::Library::load_with_flags(&lib, win::LOAD_LIBRARY_SEARCH_SYSTEM32)
    }
    .context("Check the Microsoft Visual C++ x64 runtime and try again")?;
    let path = lib.to_str().context("Runtime path must be UTF-8")?;
    // ort 2.0.0-rc.10 can panic when platform libraries are missing.
    std::panic::catch_unwind(|| ort::init_from(path).commit())
        .map_err(|_| anyhow::anyhow!("Could not load ONNX Runtime on this device"))??;
    Ok(())
}

pub struct Tagger {
    session: Session,
    labels: Vec<Option<String>>,
}
impl Tagger {
    pub fn open(root: &Path, cancel: &AtomicBool) -> Result<Self> {
        let folder = dir(root);
        for s in [LABELS, MODEL] {
            check(&folder, s, cancel)?;
        }
        open_runtime(&folder, cancel)?;
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get().saturating_sub(1).clamp(1, 6));
        let session = Session::builder()?
            .with_intra_threads(threads)?
            .commit_from_file(folder.join(MODEL.0))?;
        let labels = fs::read_to_string(folder.join(LABELS.0))?
            .lines()
            .skip(1)
            .map(|l| {
                let mut parts = l.rsplitn(3, ',');
                parts.next()?;
                if parts.next()? != "0" {
                    return None;
                }
                Some(
                    parts
                        .next()?
                        .split_once(',')?
                        .1
                        .trim_matches('"')
                        .replace('_', " ")
                        .replace("\"\"", "\""),
                )
            })
            .collect();
        Ok(Self { session, labels })
    }
    pub fn predict(&mut self, file: &Path) -> Result<Vec<(String, f32)>> {
        let input = preprocess(file)?;
        let output = self
            .session
            .run(ort::inputs![ort::value::Tensor::from_array((
                [1usize, 448, 448, 3],
                input
            ))?])?;
        let (_, scores) = output[0].try_extract_tensor::<f32>()?;
        ensure!(scores.len() == self.labels.len(), "Invalid tag dictionary");
        let mut tags: Vec<_> = scores
            .iter()
            .zip(&self.labels)
            .filter_map(|(&p, tag)| {
                if !(0.20..=1.).contains(&p) {
                    return None;
                }
                Some((tag.as_ref()?.clone(), p))
            })
            .collect();
        tags.sort_by(|a, b| b.1.total_cmp(&a.1));
        tags.truncate(48);
        Ok(tags)
    }
}
fn preprocess(file: &Path) -> Result<Vec<f32>> {
    let mut reader = ImageReader::open(file)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(12000);
    limits.max_image_height = Some(12000);
    limits.max_alloc = Some(300 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    // WD14 expects the long edge at 448 px, white padding and unscaled BGR.
    let image = image.resize(448, 448, FilterType::CatmullRom).to_rgba8();
    let mut batch = vec![255.; 448 * 448 * 3];
    let left = (448 - image.width()) / 2;
    let top = (448 - image.height()) / 2;
    for (x, y, p) in image.enumerate_pixels() {
        let off = (((y + top) * 448 + x + left) * 3) as usize;
        for i in 0..3 {
            batch[off + i] = 255. - (255. - p[2 - i] as f32) * p[3] as f32 / 255.;
        }
    }
    Ok(batch)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tagger_rejects_corrupt_and_canceled_downloads() {
        let s = FileSpec("dummy", 3, "invalid");
        for canceled in [true, false] {
            assert!(
                transfer(
                    &b"abc"[..],
                    std::io::sink(),
                    s,
                    &AtomicBool::new(canceled),
                    |_| {}
                )
                .is_err()
            );
        }
    }
    #[test]
    fn rejects_modified_runtime_before_loading() -> Result<()> {
        let d = tempfile::tempdir()?;
        fs::write(d.path().join(RUNTIME.0), b"not the verified runtime")?;
        let error = open_runtime(d.path(), &AtomicBool::new(false)).unwrap_err();
        ensure!(
            error.to_string().contains("integrity check"),
            "Unexpected error {error}"
        );
        Ok(())
    }
    #[test]
    fn bgr_and_white_padding() -> Result<()> {
        let d = tempfile::tempdir()?;
        let p = d.path().join("x.png");
        image::RgbImage::from_pixel(12, 6, image::Rgb([200, 21, 33])).save(&p)?;
        let buf = preprocess(&p)?;
        assert_eq!(&buf[..3], &[255.; 3]);
        let mid = 224 * 448 * 3;
        assert_eq!(&buf[mid..mid + 3], &[33., 21., 200.]);
        Ok(())
    }
    #[test]
    #[ignore = "Use locally cached pinned model, labels and runtime archive"]
    fn live_wd14() -> Result<()> {
        let cache = PathBuf::from(std::env::var("BNO_WD14")?);
        let d = tempfile::tempdir()?;
        let folder = dir(d.path());
        fs::create_dir_all(&folder)?;
        let cancel = AtomicBool::new(false);
        for s in [LABELS, MODEL] {
            fs::copy(cache.join(s.0), folder.join(s.0))?;
        }
        check(&cache, PACKAGE, &cancel)?;
        unpack(
            File::open(cache.join(PACKAGE.0))?,
            &mut File::create(folder.join(RUNTIME.0))?,
            &cancel,
        )?;
        let mut tagger = Tagger::open(d.path(), &cancel)?;
        let tags = tagger.predict(Path::new(&std::env::var("BNO_WD14_IMAGE")?))?;
        eprintln!("{} general tags detected", tags.len());
        assert!(!tags.is_empty());
        Ok(())
    }
}
