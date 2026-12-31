//! Native LoRA training. Dataset analysis reads headers, captions and candidate duplicates.
//! Prepare and verification do disk work and belong on the worker thread.
pub mod cache;
mod checkpoint;
mod engine;
mod managed;
pub use managed::previous_managed;
pub mod prepared;
pub mod review;
mod subject;
pub use engine::{CUDA_ENGINE_INFO, ENGINE_INFO, VERSION, install_cuda_engine, install_engine};

use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, tensor::Metadata};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::{NamedTempFile, TempDir};

/// Goals change training defaults, caption suggestions and evaluation. They all
/// use the same attention LoRA objective supported by the pinned worker.
#[derive(Debug, Copy, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum Goal {
    Character,
    #[default]
    Style,
    Object,
    Concept,
}

impl Goal {
    pub const ALL: [Self; 4] = [Self::Character, Self::Style, Self::Object, Self::Concept];

    pub fn label(self) -> &'static str {
        match self {
            Self::Character => "Character",
            Self::Style => "Style",
            Self::Object => "Object",
            Self::Concept => "Concept",
        }
    }

    pub fn guide(self) -> &'static str {
        match self {
            Self::Character => "Teach an identity. Vary poses and outfits. Keep faces in frame.",
            Self::Style => "Teach a look. Vary subjects and describe the scene in each caption.",
            Self::Object => {
                "Teach a particular item. Include the complete shape from several angles."
            }
            Self::Concept => {
                "Teach an effect or interaction. Vary subjects and preserve their relationship."
            }
        }
    }

    pub fn validation(self, trigger: &str) -> String {
        let scene = match self {
            Self::Character => "wearing a denim jacket, walking by a lake, profile view",
            Self::Style => "a red train crossing a mountain pass at sunrise",
            Self::Object => "on a wooden table, three quarter view, soft side lighting",
            Self::Concept => "a glass sculpture in a garden, wide shot, late afternoon",
        };
        format!("{}, {scene}", trigger.trim())
    }

    fn trigger(self) -> &'static str {
        match self {
            Self::Character => "bnora",
            Self::Style => "in this style",
            Self::Object => "bnoitem",
            Self::Concept => "bnoeffect",
        }
    }
}

#[derive(Debug, Copy, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum Preference {
    Quick,
    Balanced,
    Thorough,
    #[default]
    Custom,
}

impl Preference {
    pub const ALL: [Self; 4] = [Self::Quick, Self::Balanced, Self::Thorough, Self::Custom];
    pub fn label(self) -> &'static str {
        match self {
            Self::Quick => "Quick",
            Self::Balanced => "Balanced",
            Self::Thorough => "Thorough",
            Self::Custom => "Custom",
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckpointStamp {
    pub bytes: u64,
    pub modified_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Training {
    pub folder: PathBuf,
    pub goal: Goal,
    #[serde(default)]
    pub preference: Preference,
    /// Original source paths are keys. Empty edits override .txt with trigger-only.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub edits: BTreeMap<PathBuf, String>,
    /// Accepted suggestions stay marked across scans and project switches.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub approved: BTreeSet<PathBuf>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub focal: BTreeMap<PathBuf, [f32; 2]>,
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub excluded: BTreeSet<PathBuf>,
    /// Architecture and prediction target. The optional file below supplies the actual weights.
    pub base: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_stamp: Option<CheckpointStamp>,
    /// Only the editable project follows Create. Queue entries freeze the choice.
    #[serde(default)]
    pub follow_create: bool,
    pub trigger: String,
    pub captions: bool,
    pub repeats: u32,
    pub rank: u32,
    pub size: u32,
    /// Keep the original resolution so disabling this project option is lossless.
    pub lighter_crops: bool,
    /// Patched CUDA and Metal workers also support FP32 on the CPU.
    pub force_cpu: bool,
    pub legacy_gpu: bool,
    pub buckets: bool,
    pub masks: bool,
    pub cache_encodings: bool,
    pub sample_checkpoints: bool,
    pub sample_prompt: String,
    pub sample_seed: u32,
    pub sample_strength: f32,
    /// An optional rendering override, independent of the training checkpoint.
    pub sample_model: Option<PathBuf>,
    pub lr: f64,
    pub resume: Option<PathBuf>,
}

impl Default for Training {
    fn default() -> Self {
        Self {
            folder: PathBuf::new(),
            goal: Goal::Style,
            preference: Preference::Balanced,
            edits: BTreeMap::new(),
            approved: BTreeSet::new(),
            focal: BTreeMap::new(),
            excluded: BTreeSet::new(),
            base: "sdxl".into(),
            checkpoint: None,
            checkpoint_sha256: None,
            checkpoint_stamp: None,
            follow_create: true,
            trigger: "in this style".into(),
            captions: false,
            repeats: 10,
            rank: 16,
            size: 512,
            lighter_crops: false,
            force_cpu: false,
            legacy_gpu: false,
            buckets: false,
            masks: false,
            cache_encodings: true,
            sample_checkpoints: false,
            sample_prompt: String::new(),
            sample_seed: 42,
            sample_strength: 0.8,
            sample_model: None,
            lr: 0.00015,
            resume: None,
        }
    }
}

/// Recognize the exact filenames emitted by the BNO build script. Plakat's
/// unmodified releases cannot do FP32 CPU training, even with --device cpu.
pub fn studio_worker(worker: &Path) -> bool {
    worker
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "bop-trainer-v2"
                    | "bop-trainer-v2-cuda"
                    | "bop-trainer-v2-cuda-cudnn"
                    | "bop-trainer-v2-metal"
            )
        })
}
pub fn legacy_capable(worker: &Path) -> bool {
    studio_worker(worker)
        && worker
            .file_stem()
            .is_some_and(|s| s.to_string_lossy().to_ascii_lowercase().ends_with("-cuda"))
}

pub fn supports_cpu_override(worker: &Path) -> bool {
    if studio_worker(worker) {
        return true;
    }
    let Some(name) = worker.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    matches!(
        name.strip_suffix(".exe").unwrap_or(&name),
        "bop-trainer" | "bop-trainer-cuda" | "bop-trainer-cuda-cudnn" | "bop-trainer-metal"
    )
}

impl Training {
    /// Use the Quick crop limit without changing the training duration, rank
    /// or configured resolution. Never enlarge a smaller custom crop.
    pub fn light_size(&self) -> u32 {
        self.size.min(if self.base == "sdxl" { 384 } else { 256 })
    }

    pub fn effective_size(&self) -> u32 {
        if self.lighter_crops {
            self.light_size()
        } else {
            self.size
        }
    }

    pub fn worker_error(&self, worker: &Path) -> Option<&'static str> {
        if self.checkpoint.is_some() && !studio_worker(worker) {
            return Some("Select the BNO v2 trainer for a local training checkpoint.");
        }
        if (self.masks || self.buckets) && !studio_worker(worker) {
            return Some("Select the v2 trainer or turn off aspect buckets and subject masks.");
        }
        if self.legacy_gpu && (!legacy_capable(worker) || self.force_cpu) {
            return Some("FP32 GPU training needs the v2 CUDA trainer and Force CPU off.");
        }
        None
    }
    pub fn sample_count(&self, dataset: &Dataset) -> usize {
        if self.excluded.is_empty() {
            dataset.samples.len()
        } else {
            dataset
                .samples
                .iter()
                .filter(|s| !self.excluded.contains(&s.path))
                .count()
        }
    }

    pub fn choose_goal(&mut self, goal: Goal) {
        if self.trigger.trim() == self.goal.trigger() {
            self.trigger = goal.trigger().into();
        }
        self.goal = goal;
        self.apply_preference(self.preference);
    }

    /// Bounded starting points, never automatic overrides of custom settings.
    pub fn apply_preference(&mut self, preference: Preference) {
        self.preference = preference;
        let (rank, repeats, lr) = match self.goal {
            Goal::Character => (16, 8, 0.0001),
            Goal::Style => (16, 10, 0.00015),
            Goal::Object => (8, 10, 0.0001),
            Goal::Concept => (16, 12, 0.00008),
        };
        let xl = self.base == "sdxl";
        (self.size, self.rank, self.repeats, self.lr) = match preference {
            Preference::Quick => (if xl { 384 } else { 256 }, rank / 2, 2, lr),
            Preference::Balanced => (512, rank, repeats, lr),
            Preference::Thorough => (if xl { 768 } else { 512 }, rank * 2, repeats, lr * 0.8),
            Preference::Custom => return,
        };
    }

    pub fn checkpoint_every(&self, steps: u32) -> u32 {
        let snapshots = match self.preference {
            Preference::Quick => 2,
            Preference::Thorough => 8,
            Preference::Custom | Preference::Balanced => 5,
        };
        steps.div_ceil(snapshots).max(1)
    }

    pub fn description<'a>(&'a self, sample: &'a Sample) -> Option<&'a str> {
        self.edits
            .get(&sample.path)
            .map(String::as_str)
            .or(sample.caption.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone, Default)]
pub struct Dataset {
    pub samples: Vec<Sample>,
    pub warnings: Vec<String>,
    pub duplicates: Vec<(usize, usize)>,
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
    let mut dataset = scan(folder)?;
    dataset.duplicates = prepared::duplicates(&dataset.samples);
    if !dataset.duplicates.is_empty() {
        dataset.warnings.push(format!(
            "{} exact duplicates. Exclude unwanted copies before training.",
            dataset.duplicates.len()
        ));
    }
    Ok(dataset)
}

fn scan(folder: &Path) -> Result<Dataset> {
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
            "{crops} images default to a centered square crop. Check the focus or use aspect buckets."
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
    let edge = u64::from(settings.effective_size().min(1024));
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
        "Choose SD 1.5, SD 2.1 or SDXL for training."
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
        "[general]\ncaption_extension = \".txt\"\n\n[[datasets]]\nresolution = {}\nbatch_size = 1\nenable_bucket = {}\n\n[[datasets.subsets]]\nimage_dir = {}\nnum_repeats = {}\nclass_tokens = {}\n",
        settings.effective_size(),
        settings.buckets,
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
    _checkpoint: Option<TempDir>,
}

/// Make the trigger the first phrase without doubling a separate trigger tag.
fn conditioned_text(trigger: &str, caption: &str) -> String {
    let text = caption.split_whitespace().collect::<Vec<_>>().join(" ");
    if text == trigger || text.starts_with(&format!("{trigger} ")) {
        return text;
    }
    let tags = text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != trigger)
        .collect::<Vec<_>>();
    if tags.is_empty() {
        trigger.to_owned()
    } else {
        format!("{trigger}, {}", tags.join(", "))
    }
}

pub fn prepare(settings: &Training, worker: &Path, run_dir: &Path) -> Result<Prepared> {
    prepare_cancelable(settings, worker, run_dir, &AtomicBool::new(false))
}

pub fn scratch_bytes(checkpoint_bytes: u64) -> u64 {
    checkpoint_bytes.saturating_add(16 * 1024 * 1024)
}

pub fn prepare_cancelable(
    settings: &Training,
    worker: &Path,
    run_dir: &Path,
    cancel: &AtomicBool,
) -> Result<Prepared> {
    prepare_with_progress(settings, worker, run_dir, cancel, &mut |_, _| {})
}

pub(crate) fn prepare_with_progress(
    settings: &Training,
    worker: &Path,
    run_dir: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<Prepared> {
    validate(settings)?;
    ensure!(
        worker.is_file(),
        "Install or select Plakat 7.21.0 to train a LoRA."
    );
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    ensure!(
        !settings.force_cpu || supports_cpu_override(worker),
        "Use a BNO trainer for CPU training or disable Force CPU in Train."
    );
    if let Some(error) = settings.worker_error(worker) {
        anyhow::bail!(error);
    }
    let mut data = scan(&settings.folder)?;
    data.samples
        .retain(|s| !settings.excluded.contains(&s.path));
    ensure!(
        data.samples.len() >= 3,
        "Include at least three readable training images."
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
        .arg(settings.effective_size().to_string())
        .arg("--lr")
        .arg(settings.lr.to_string())
        .arg("--checkpoint-every")
        .arg(settings.checkpoint_every(steps).to_string())
        .args(["--log-every", "1"])
        .env_remove("PLAKAT_TRAIN_SINGLE_FILE")
        .env("NO_COLOR", "1")
        .env("RUST_LOG", "info");
    for k in ["BNO_TRAIN_CACHE", "BNO_BUCKETS", "BNO_MASKS", "BNO_FP32"] {
        command.env_remove(k);
    }
    if studio_worker(worker) {
        command.arg("--bop-studio");
        if settings.cache_encodings {
            command.env(
                "BNO_TRAIN_CACHE",
                dir.parent().unwrap_or(&dir).join(".encodings-v2"),
            );
        }
        if settings.buckets {
            command.env("BNO_BUCKETS", "1");
        }
        if settings.masks {
            command.env("BNO_MASKS", "1");
        }
        if settings.legacy_gpu {
            command.env("BNO_FP32", "1").args(["--device", "cuda"]);
        }
    }
    if settings.force_cpu {
        command.args(["--device", "cpu"]);
    }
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
            "Select the Bop trainer for individual captions or turn off per-image captions."
        );
        // The patched worker explicitly accepts this flag. An older worker
        // should fail early rather than silently ignoring user captions.
        command.arg("--bop-captions");
    }
    if let Some(resume) = &settings.resume {
        ensure!(
            studio_worker(worker) || !resume.with_extension("bnostate").try_exists()?,
            "Select the v2 trainer to restore optimizer state."
        );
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
    let cache = dir.parent().unwrap_or(&dir).join(".prepared-v1");
    for (i, sample) in data.samples.iter().enumerate() {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let target = staging.path().join(format!("{i:010}.png"));
        let focal = settings
            .focal
            .get(&sample.path)
            .copied()
            .unwrap_or([0.5; 2]);
        prepared::prepare_image(&sample.path, &target, settings, focal, &cache)
            .with_context(|| format!("Cannot prepare {}", sample.path.display()))?;
        if settings.captions
            && let Some(text) = settings.description(sample)
        {
            ensure!(
                text.len() <= 16_384,
                "Caption exceeds 16 KiB for {}",
                sample.path.display()
            );
            fs::write(
                target.with_extension("txt"),
                conditioned_text(settings.trigger.trim(), text),
            )?;
        }
    }
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let checkpoint = checkpoint::prepare(settings, &dir, &mut command, cancel, progress)?;
    Ok(Prepared {
        _checkpoint: checkpoint,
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
