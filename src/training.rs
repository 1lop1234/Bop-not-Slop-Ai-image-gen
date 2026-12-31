//! Native style training. Dataset analysis reads headers and captions only.
//! Prepare and verification do disk work and belong on the worker thread.
pub mod cache;
mod engine;
mod managed;
pub use engine::{CUDA_ENGINE_INFO, ENGINE_INFO, VERSION, install_cuda_engine, install_engine};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageReader, imageops::FilterType};
use safetensors::{Dtype, tensor::Metadata};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::{NamedTempFile, TempDir};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Training {
    pub folder: PathBuf,
    /// Plakat's built-in Hugging Face aliases, not local checkpoint names.
    pub base: String,
    pub trigger: String,
    pub captions: bool,
    pub repeats: u32,
    pub rank: u32,
    pub size: u32,
    pub lr: f64,
    pub resume: Option<PathBuf>,
}

impl Default for Training {
    fn default() -> Self {
        Self {
            folder: PathBuf::new(),
            base: "sdxl".into(),
            trigger: "in this style".into(),
            captions: false,
            repeats: 10,
            rank: 16,
            size: 512,
            lr: 0.00015,
            resume: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Dataset {
    pub samples: Vec<Sample>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Sample {
    pub path: PathBuf,
    pub caption: Option<String>,
    pub width: u32,
    pub height: u32,
}

fn caption(path: &Path) -> Result<Option<String>> {
    let path = path.with_extension("txt");
    if !path.try_exists()? {
        return Ok(None);
    }
    ensure!(
        path.symlink_metadata()?.is_file(),
        "Caption must be a regular file."
    );
    let mut text = String::new();
    File::open(path)?.take(16_385).read_to_string(&mut text)?;
    ensure!(text.len() <= 16_384, "Caption exceeds 16 KiB.");
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    ensure!(!trimmed.is_empty(), "Empty caption.");
    Ok(Some(trimmed.to_string()))
}

/// One folder, no recursion and no special naming convention. Skip symlinks
/// and unsupported files. Keep a stable order across operating system scans.
pub fn inspect(folder: &Path) -> Result<Dataset> {
    ensure!(
        !folder.as_os_str().is_empty(),
        "Choose a folder with at least three training images."
    );
    let mut files = Vec::new();
    for entry in fs::read_dir(folder).context("Cannot read the training folder")? {
        let entry = entry?;
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|x| x.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp") && entry.file_type()?.is_file() {
            files.push(path);
        }
    }
    files.sort_unstable();
    let mut dataset = Dataset::default();
    let mut missing = 0;
    let mut crops = 0;
    for path in files {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let (width, height) = match image::image_dimensions(&path) {
            Ok((w, h)) if w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 48_000_000 => (w, h),
            Ok(_) => {
                dataset
                    .warnings
                    .push(format!("{name} skipped. Resize to at most 48 megapixels."));
                continue;
            }
            Err(err) => {
                dataset.warnings.push(format!("{name} skipped. {err}"));
                continue;
            }
        };
        let caption = match caption(&path) {
            Ok(text) => text,
            Err(e) => {
                dataset.warnings.push(format!("{name} • {e}"));
                None
            }
        };
        missing += usize::from(caption.is_none());
        crops += usize::from(width != height);
        dataset.samples.push(Sample {
            path,
            caption,
            width,
            height,
        });
    }
    if dataset.samples.len() < 3 {
        dataset.warnings.push(
            "Add at least three readable JPG, PNG or WebP images directly in this folder.".into(),
        );
    }
    if crops > 0 {
        dataset.warnings.push(format!(
            "{crops} images will be cropped to a centered square for training."
        ));
    }
    if missing > 0 {
        dataset
            .warnings
            .push(format!("{missing} images have no usable .txt caption."));
    }
    Ok(dataset)
}

/// Conservative planning allowance in GiB. This is not a measured GPU peak.
/// Each batch reuses precomputed latents. Budget FP32 for the CPU worker.
pub fn memory_gib(settings: &Training, images: usize) -> u32 {
    let xl = settings.base == "sdxl";
    let edge = u64::from(settings.size.min(1024));
    let base = if xl { 9 } else { 5 };
    let activation = (if xl { 9 } else { 6 } * edge * edge).div_ceil(512 * 512);
    let adapters = (u64::from(settings.rank) * if xl { 2 } else { 1 }).div_ceil(16);
    let token_cache = if settings.captions {
        77 * if xl { 2048 } else { 1024 } * 4
    } else {
        0
    };
    let latents = ((edge / 8).pow(2) * 16 + token_cache) * (images.min(u32::MAX as usize) as u64);
    (base + activation + adapters + latents.div_ceil(1 << 30)).min(u32::MAX as u64) as u32
}

fn validate(s: &Training) -> Result<()> {
    ensure!(
        matches!(s.base.as_str(), "sd15" | "sd21" | "sdxl"),
        "Choose SD 1.5, SD 2.1 or SDXL for style training."
    );
    ensure!(
        !s.trigger.trim().is_empty()
            && s.trigger.len() <= 1024
            && !s.trigger.chars().any(char::is_control),
        "Enter a short trigger phrase on a single line."
    );
    ensure!(
        (1..=1000).contains(&s.repeats),
        "Choose 1 to 1,000 repeats."
    );
    ensure!(
        (1..=128).contains(&s.rank),
        "Choose a LoRA rank from 1 to 128."
    );
    ensure!(
        (128..=1024).contains(&s.size) && s.size.is_multiple_of(64),
        "Choose a multiple of 64 between 128 and 1024 pixels."
    );
    ensure!(
        (1e-7..=1e-2).contains(&s.lr),
        "Use a learning rate between 0.0000001 and 0.01."
    );
    Ok(())
}

/// Export only the dataset config, including optional per-image .txt captions.
/// Keep original folder names and refuse to overwrite a previous config.
pub fn export_kohya(settings: &Training, dest: &Path) -> Result<()> {
    validate(settings)?;
    let folder = std::path::absolute(&settings.folder)?;
    ensure!(
        !settings.folder.as_os_str().is_empty() && folder.is_dir(),
        "Choose a training folder first."
    );
    let path = folder
        .to_str()
        .context("The folder name must be valid Unicode for TOML export.")?;
    // JSON string escaping is TOML-compatible for these basic strings.
    let quote = |s: &str| serde_json::to_string(s).map(|s| s.replace('\u{7f}', "\\u007f"));
    let config = format!(
        "[general]\ncaption_extension = \".txt\"\n\n[[datasets]]\nresolution = {}\nbatch_size = 1\n\n[[datasets.subsets]]\nimage_dir = {}\nnum_repeats = {}\nclass_tokens = {}\n",
        settings.size,
        quote(path)?,
        settings.repeats,
        quote(settings.trigger.trim())?
    );
    let mut file = NamedTempFile::new_in(
        std::path::absolute(dest)?
            .parent()
            .context("Choose a config file path.")?,
    )?;
    file.write_all(config.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist_noclobber(dest)
        .context("Cannot save config. Choose a new file name.")?;
    Ok(())
}

#[derive(Debug)]
pub struct Prepared {
    pub command: Command,
    pub output: PathBuf,
    pub steps: u32,
    // Dropped after the supervised child exits, including cancel and failure.
    _staging: TempDir,
}

fn stage_image(sample: &Sample, target: &Path, size: u32) -> Result<()> {
    let mut reader = ImageReader::open(&sample.path)?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(384 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    ensure!(
        decoder.dimensions() == (sample.width, sample.height),
        "Image changed during preparation. Scan again."
    );
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    // Plakat resizes to a square without preserving aspect. Crop once first.
    let edge = image.width().min(image.height());
    let square = image.crop_imm(
        (image.width() - edge) / 2,
        (image.height() - edge) / 2,
        edge,
        edge,
    );
    drop(image);
    let square = square.resize_exact(size, size, FilterType::Lanczos3);
    // Composite transparency on white instead of training on hidden RGB data.
    let rgb = if square.color().has_alpha() {
        let mut rgb = image::RgbImage::from_pixel(size, size, image::Rgb([255; 3]));
        for (pixel, rgba) in rgb.pixels_mut().zip(square.to_rgba8().pixels()) {
            let alpha = u16::from(rgba[3]);
            for ch in 0..3 {
                pixel[ch] = ((u16::from(rgba[ch]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
            }
        }
        rgb
    } else {
        square.into_rgb8()
    };
    rgb.save(target)?;
    Ok(())
}

pub fn prepare(settings: &Training, worker: &Path, run_dir: &Path) -> Result<Prepared> {
    prepare_cancelable(settings, worker, run_dir, &AtomicBool::new(false))
}

pub fn prepare_cancelable(
    settings: &Training,
    worker: &Path,
    run_dir: &Path,
    cancel: &AtomicBool,
) -> Result<Prepared> {
    validate(settings)?;
    ensure!(
        worker.is_file(),
        "Install or select Plakat 7.21.0 to train a LoRA."
    );
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let data = inspect(&settings.folder)?;
    ensure!(
        data.samples.len() >= 3,
        "Choose a folder containing at least three readable training images."
    );
    let steps = u32::try_from(data.samples.len())?
        .checked_mul(settings.repeats)
        .context("Training step count overflow.")?;
    let dir = std::path::absolute(run_dir)?;
    fs::create_dir_all(&dir)?;
    let output = dir.join(format!("style-{}.safetensors", settings.base));
    for item in fs::read_dir(&dir)? {
        let entry = item?;
        ensure!(
            !entry
                .file_name()
                .to_string_lossy()
                .to_ascii_lowercase()
                .ends_with(".safetensors"),
            "Use a new run folder to protect saved checkpoints."
        );
    }
    let staging = tempfile::Builder::new()
        .prefix(".training-")
        .tempdir_in(&dir)?;
    let mut command = Command::new(std::path::absolute(worker)?);
    command
        .args(["style", "train", "--base", &settings.base, "--from-dir"])
        .arg(staging.path())
        .arg(format!("--trigger={}", settings.trigger.trim()))
        .arg("--out")
        .arg(&output)
        .arg("--steps")
        .arg(steps.to_string())
        .arg("--rank")
        .arg(settings.rank.to_string())
        .arg("--size")
        .arg(settings.size.to_string())
        .arg("--lr")
        .arg(settings.lr.to_string())
        .arg("--checkpoint-every")
        .arg(steps.div_ceil(5).to_string())
        .args(["--log-every", "1"])
        .env_remove("PLAKAT_TRAIN_SINGLE_FILE")
        .env("NO_COLOR", "1")
        .env("RUST_LOG", "info");
    // Candle and Rayon both honor this limit. Leave a hardware thread
    // available for the studio unless the user already set an override.
    if std::env::var_os("RAYON_NUM_THREADS").is_none()
        && let Ok(threads) = std::thread::available_parallelism()
        && threads.get() > 2
    {
        command.env("RAYON_NUM_THREADS", (threads.get() - 1).to_string());
    }
    // On Linux sysinfo in v7.21.0 mistakes the unversioned binary's own
    // Tokio threads for separate jobs. Our queue serializes model workers.
    #[cfg(target_os = "linux")]
    if worker.file_name().is_some_and(|s| s == "plakat") {
        command.arg("--enable-multiple-instances");
    }
    if settings.captions {
        ensure!(
            !worker
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .starts_with("plakat-v"),
            "Choose the bundled Bop trainer for captions, or turn off .txt captions."
        );
        // The patched worker explicitly accepts this flag. An older worker
        // should fail early rather than silently ignoring user captions.
        command.arg("--bop-captions");
    }
    if let Some(resume) = &settings.resume {
        let step = resume
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.rsplit_once("-step"))
            .and_then(|(_, n)| n.parse::<u32>().ok())
            .context("Choose a numbered training checkpoint ending in -stepN.safetensors.")?;
        ensure!(
            step > 0 && step < steps,
            "Increase repeats so the total exceeds the saved checkpoint step."
        );
        ensure!(
            verify_rank(resume)? == settings.rank as usize,
            "Match the checkpoint rank to resume training."
        );
        command.arg("--resume").arg(std::path::absolute(resume)?);
    }
    for (i, sample) in data.samples.iter().enumerate() {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let target = staging.path().join(format!("{i:010}.png"));
        stage_image(sample, &target, settings.size)
            .with_context(|| format!("Cannot prepare {}", sample.path.display()))?;
        if settings.captions
            && let Some(text) = &sample.caption
        {
            let trigger = settings.trigger.trim();
            let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let condition = if text == trigger
                || text.starts_with(&format!("{trigger},"))
                || text.starts_with(&format!("{trigger} "))
            {
                text
            } else {
                format!("{trigger}, {text}")
            };
            fs::write(target.with_extension("txt"), condition)?;
        }
    }
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    Ok(Prepared {
        command,
        output,
        steps,
        _staging: staging,
    })
}

/// Match the measured progress lines emitted by Plakat, ignoring download
/// ratios, unrelated logging and checkpoint announcements.
pub fn progress(line: &str) -> Option<(u32, u32)> {
    let (_, rest) = line.split_once("-style-train ")?;
    let (done, total) = rest.split_whitespace().next()?.split_once('/')?;
    let (done, total) = (done.parse().ok()?, total.parse().ok()?);
    (done > 0 && done <= total).then_some((done, total))
}

/// Verify the pinned worker's Kohya UNet format and stream the payload to
/// reject nonfinite output after an unstable optimizer step. No model load.
pub fn verify(output: &Path) -> Result<()> {
    verify_rank(output).map(|_| ())
}

fn verify_rank(path: &Path) -> Result<usize> {
    ensure!(
        path.symlink_metadata()
            .context("The trainer did not produce a LoRA.")?
            .is_file(),
        "Expected a regular LoRA file."
    );
    let mut file = BufReader::with_capacity(128 * 1024, File::open(path)?);
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let header_len = u64::from_le_bytes(size);
    ensure!(header_len <= 8 * 1024 * 1024, "Invalid LoRA header size.");
    let mut header = vec![0; header_len as usize];
    file.read_exact(&mut header)?;
    let metadata: Metadata = serde_json::from_slice(&header).context("Invalid LoRA metadata.")?;
    ensure!(
        metadata.data_len() as u64
            == file
                .get_ref()
                .metadata()?
                .len()
                .saturating_sub(8 + header_len),
        "Incomplete LoRA output."
    );
    let mut rank = None;
    let mut pairs = 0;
    for key in metadata.offset_keys() {
        let Some(stem) = key.strip_suffix(".lora_down.weight") else {
            continue;
        };
        ensure!(
            stem.starts_with("lora_unet_"),
            "Expected a UNet style adapter."
        );
        let down = metadata.info(&key).context("Missing down projection.")?;
        let up = metadata
            .info(&format!("{stem}.lora_up.weight"))
            .context("Missing up projection.")?;
        let alpha = metadata
            .info(&format!("{stem}.alpha"))
            .context("Missing alpha.")?;
        ensure!(
            down.dtype == Dtype::F16
                && up.dtype == Dtype::F16
                && alpha.dtype == Dtype::F32
                && alpha.shape.is_empty(),
            "Unexpected LoRA data type."
        );
        ensure!(
            down.shape.len() == 2
                && up.shape.len() == 2
                && down.shape[0] == up.shape[1]
                && !down.shape.contains(&0)
                && !up.shape.contains(&0),
            "Invalid LoRA projection shapes."
        );
        ensure!(
            *rank.get_or_insert(down.shape[0]) == down.shape[0],
            "Mismatched LoRA ranks."
        );
        pairs += 1;
    }
    let rank = rank.context("Missing LoRA weight pairs.")?;
    ensure!(
        metadata.tensors().len() == pairs * 3,
        "Unexpected tensors in LoRA output."
    );
    let mut buf = [0; 32 * 1024];
    let mut trained = false;
    for key in metadata.offset_keys() {
        let tensor = metadata.info(&key).context("Missing LoRA tensor.")?;
        if tensor.dtype == Dtype::F32 {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes)?;
            ensure!(
                f32::from_le_bytes(bytes) == rank as f32,
                "Wrong LoRA alpha."
            );
            continue;
        }
        let mut remain = tensor.data_offsets.1 - tensor.data_offsets.0;
        let is_up = key.ends_with(".lora_up.weight");
        while remain > 0 {
            let n = remain.min(buf.len());
            file.read_exact(&mut buf[..n])?;
            for bytes in buf[..n].chunks_exact(2) {
                let value = u16::from_le_bytes([bytes[0], bytes[1]]);
                ensure!(
                    value & 0x7c00 != 0x7c00,
                    "Training produced invalid values. Reduce the learning rate."
                );
                trained |= is_up && (value & 0x7fff) != 0;
            }
            remain -= n;
        }
    }
    ensure!(trained, "The adapter contains only zero updates.");
    Ok(rank)
}

#[cfg(test)]
mod tests;
