mod browse;
mod files;
mod index;
pub(crate) use files::Slot;
mod offer;
mod previews;
mod recovery;
mod removal;
mod starter;
mod trash;
mod updater;
mod welcome;
use crate::{
    discover::{Browser, Discovery},
    icons::{Icon, external_link},
    instance::Workspace,
};
use crate::{sky::*, ui::*};
use anyhow::{Context as _, Result};
use bop_not_slop::{
    catalog::{self, Kind, Model},
    export::Format,
    generation::{DetailSlot, Generation, Lora},
    recipe::Recipe,
    runtime::*,
    training::{self, Dataset, Training},
};
use eframe::egui::*;
use previews::{Lookup, Previews};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{atomic::Ordering, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Serialize, Deserialize, Debug, Default, PartialEq, Clone, Copy)]
pub enum Page {
    #[default]
    Discover,
    Library,
    Create,
    Train,
    History,
    Queue,
    Setup,
}
#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
pub struct State {
    pub starred_images: HashSet<u64>,
    pub advanced_sampling: bool,
    pub hide_step_previews: bool,
    pub wipe_compare: bool,
    pub model_root: Option<PathBuf>,
    pub page: Page,
    pub view: View,
    pub discovery: Discovery,
    pub workers: Workers,
    pub setup_attempted: bool,
    pub welcome_seen: bool,
    pub speed_offer_seen: bool,
    pub trainer_v2_checked: bool,
    pub jpeg_quality: Option<u8>,
    pub updates: bop_not_slop::updates::Preferences,
    pub jobs: Vec<Job>,
    pub gen_settings: Generation,
    pub training: Training,
    pub projects: std::collections::BTreeMap<PathBuf, Training>,
    pub favorites: HashSet<String>,
    pub selected: String,
    pub viewing: Option<u64>,
    pub compare: Option<u64>,
    pub parent: Option<u64>,
    pub detector: Option<PathBuf>,
    pub(crate) detector_folders: crate::studio::detector_folders::Folders,
    pub snapshot: Option<Generation>,
}

pub enum Pick {
    File,
    Match(Box<Model>),
    Folder,
    WelcomeFolder,
    Storage,
    Dataset,
    Renderer,
    Trainer,
    Resume,
    TrainingCheckpoint(PathBuf),
    Init,
    Mask,
    Vae,
    ClipL,
    ClipG,
    T5,
    Llm,
    Detector,
    DetectorFolder,
    CharacterProfile(PathBuf),
    CharacterAdapter(PathBuf),
    ControlModel(String),
    ControlImage,
    DetailFile(usize, DetailSlot),
    Upscaler,
    Export(PathBuf, Format),
    TaggedPng(PathBuf, Box<Recipe>),
    Kohya(Box<Training>),
    SaveRecipe(Vec<u8>),
    LoadRecipe,
}

pub enum Msg {
    ModelTrashed(Result<()>),
    UpdateChecked(Result<String>),
    Recipe(Box<Recipe>),
    ImageRecipe(Option<PathBuf>, Box<bop_not_slop::recipe::png::Imported>),
    Loaded(Result<index::Loaded>),
    IndexSaved(u64, Result<()>),
    Picks(u64, Result<Box<starter::Picks>>),
    StorageFree(PathBuf, Result<u64>),
    Suggested(Vec<(String, PathBuf)>),
    FileChecked(Slot, u64, files::Checked),
    SpeedInputs(usize, bool),
    Scanned(Vec<Model>, Page, bool, Vec<String>),
    Hits(usize, usize, Result<Vec<Model>>),
    Linked(String, Box<Model>),
    Selected(Pick, PathBuf),
    Inspected(u64, PathBuf, Result<Dataset>),
    TrainingCheckpoint(PathBuf, Box<Model>),
    Review(u64, training::review::Review),
    SampleReview(Vec<(u64, String)>),
    Texture(u64, String, Result<ColorImage>),
    Detected(PathBuf, Vec<[f32; 4]>),
    DetectorIndex(Vec<PathBuf>),
    Hardware(String, u32, Option<u64>),
    Browse(Pick),
    Entries(u64, Result<Vec<(PathBuf, bool)>>),
    Exported(PathBuf),
    Note(String),
    Error(String),
}

pub struct Studio {
    pub live: crate::live::Live,
    pub(crate) benchmark: crate::benchmark::Benchmark,
    pub embedded: Option<(PathBuf, Box<bop_not_slop::recipe::png::Imported>)>,
    pub captions: crate::captions::CaptionStudio,
    pub(crate) files: files::Files,
    pub root: PathBuf,
    index: index::Writer,
    index_issue: Option<String>,
    _lock: fs::File,
    pub s: State,
    pub sky: Sky,
    pub models: Vec<Model>,
    pub query: String,
    pub family: String,
    pub kind: Kind,
    pub saved: bool,
    pub browser: Browser,
    pub tokens: [String; 2],
    pub pending: usize,
    pub serial: usize,
    pub note: String,
    pub failed: bool,
    pub hardware: String,
    pub vram: u32,
    pub available_ram: Option<u64>,
    pub data: Option<Dataset>,
    pub review: Option<training::review::Review>,
    pub review_epoch: u64,
    pub analyzing: bool,
    pub boxes: Vec<[f32; 4]>,
    pub start_box: Option<Pos2>,
    pub active: Option<Active>,
    pub(crate) step_texture: Option<TextureHandle>,
    pub(crate) batch_count: u32,
    pub ctx: Context,
    rx: mpsc::Receiver<Msg>,
    tx: mpsc::Sender<Msg>,
    thumbs: Previews,
    dirty: Option<Instant>,
    pub(crate) cache_ready: bool,
    pub left: bool,
    pub right: bool,
    pub pic: usize,
    pub show_source: bool,
    pub elapsed: f32,
    start: Instant,
    pub history: usize,
    pub(crate) variation_requested: bool,
    pub(crate) variations: Option<crate::studio::variations::Variations>,
    pub(crate) starred_only: bool,
    pub(crate) history_selection: Option<u64>,
    pub(crate) compare_at: f32,
    warning: bool,
    exported: Option<PathBuf>,
    welcome: welcome::Welcome,
    starter: starter::Starter,
    browse: Option<browse::Browser>,
    starter_install: Option<starter::Install>,
    offer: offer::Offer,
    scans: usize,
    pub local_query: String,
    pub(crate) retry_review: Option<(u64, crate::studio::Retry)>,
    pub lora_trials: std::collections::HashMap<PathBuf, PathBuf>,
    pub checking_updates: bool,
    dismiss_update: bool,
    pub(crate) restart: Option<mpsc::Sender<bop_not_slop::updates::install::Prepared>>,
    pub(crate) save_to_pictures: bool,
    pub(crate) dialogs: std::sync::Arc<()>,
    transfer: Option<updater::Transfer>,
    removal: Option<removal::Removal>,
}

pub fn decode(path: Option<PathBuf>, remote: Option<Model>, bound: u32) -> Result<ColorImage> {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(12000);
    limits.max_image_height = Some(12000);
    limits.max_alloc = Some(384 * 1024 * 1024);
    let img = if let Some(path) = path {
        let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
        reader.limits(limits);
        let mut decoder = reader.into_decoder()?;
        let rotation = image::ImageDecoder::orientation(&mut decoder)?;
        let mut image = image::DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(rotation);
        image
    } else {
        let data = catalog::preview(&remote.context("Missing preview")?)?;
        let mut reader =
            image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format()?;
        reader.limits(limits);
        reader.decode()?
    };
    let img = if img.width().max(img.height()) > bound {
        img.thumbnail(bound, bound)
    } else {
        img
    };
    Ok(ColorImage::from_rgba_unmultiplied(
        [img.width() as usize, img.height() as usize],
        img.to_rgba8().as_raw(),
    ))
}

impl Studio {
    #[cfg(test)]
    pub fn new(ctx: &Context, root: PathBuf, start: Instant) -> Result<Self> {
        let workspace = Workspace::claim(root)?.context("This workspace is already open")?;
        Self::from_workspace(ctx, workspace, start)
    }

    pub fn from_workspace(ctx: &Context, workspace: Workspace, start: Instant) -> Result<Self> {
        let (root, lock) = workspace.into_parts();
        setup(ctx);
        let fresh =
            !root.join("studio.json").exists() && !root.join("studio.previous.json").exists();
        let (mut state, recovered) = recovery::load(&root)?;
        recover(&mut state.jobs);
        let (tx, rx) = mpsc::channel();
        let mut app = Self {
            live: Default::default(),
            benchmark: Default::default(),
            embedded: None,
            captions: Default::default(),
            files: Default::default(),
            root,
            index: Default::default(),
            index_issue: None,
            _lock: lock,
            s: state,
            sky: Sky::new(ctx),
            models: vec![],
            query: String::new(),
            family: "All".into(),
            kind: Kind::Other,
            saved: false,
            browser: Browser::default(),
            tokens: Default::default(),
            pending: 0,
            serial: 0,
            note: String::new(),
            failed: false,
            hardware: "Checking devices…".into(),
            vram: 0,
            available_ram: None,
            data: None,
            analyzing: false,
            review: None,
            review_epoch: 0,
            boxes: vec![],
            start_box: None,
            active: None,
            step_texture: None,
            batch_count: 1,
            ctx: ctx.clone(),
            rx,
            tx,
            thumbs: Previews::default(),
            dirty: None,
            cache_ready: false,
            left: false,
            right: false,
            pic: 0,
            show_source: false,
            elapsed: 0.,
            start,
            history: 0,
            variation_requested: false,
            variations: None,
            starred_only: false,
            history_selection: None,
            compare_at: 0.5,
            warning: false,
            exported: None,
            browse: None,
            starter: Default::default(),
            starter_install: None,
            welcome: welcome::Welcome::default(),
            offer: offer::Offer::default(),
            scans: 0,
            local_query: String::new(),
            retry_review: None,
            lora_trials: Default::default(),
            checking_updates: false,
            dismiss_update: false,
            restart: None,
            save_to_pictures: false,
            dialogs: Default::default(),
            transfer: None,
            removal: None,
        };
        app.welcome.fresh = fresh;
        app.load_index();
        app.scan_detectors(None);
        app.spawn(|| {
            let (desc, vram, ram) = bop_not_slop::hardware::detect();
            Ok(Msg::Hardware(desc, vram, ram))
        });
        if app.s.page == Page::Train && !app.s.training.folder.as_os_str().is_empty() {
            app.inspect();
        }
        if let Some(note) = recovered {
            app.say(note);
        }
        Ok(app)
    }
    pub fn say(&mut self, msg: impl Into<String>) {
        self.exported = None;
        self.warning = false;
        self.note = msg.into();
        self.failed = false;
    }
    pub(crate) fn warn(&mut self, msg: impl Into<String>) {
        self.say(msg);
        self.warning = true;
    }
    pub fn error(&mut self, e: impl Into<String>) {
        self.exported = None;
        self.warning = false;
        self.note = e.into();
        self.failed = true;
    }
    pub fn spawn(&self, f: impl FnOnce() -> Result<Msg> + Send + 'static) {
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        thread::spawn(move || {
            let m = f().unwrap_or_else(|e| Msg::Error(format!("{e:#}")));
            let _ = tx.send(m);
            ctx.request_repaint();
        });
    }
    pub fn texture(
        &mut self,
        path: Option<&Path>,
        remote: Option<&Model>,
        size: u32,
    ) -> Option<TextureHandle> {
        let key = match (path, remote) {
            (Some(path), _) => format!("local/{size}/{}", path.display()),
            (None, Some(model)) => format!("remote/{size}/{}", model.preview),
            _ => return None,
        };
        let generation = match self.thumbs.lookup(&key) {
            Lookup::Cached(texture) => return texture,
            Lookup::Load(generation) => generation,
        };
        let path = path.map(Path::to_owned);
        let remote = remote.cloned();
        let cache = self.root.join("covers-v1");
        self.spawn(move || {
            let result = match remote {
                Some(model) => previews::cover(&model, &cache, size),
                None => decode(path, None, size),
            };
            Ok(Msg::Texture(generation, key, result))
        });
        None
    }
    #[cfg(test)]
    pub(crate) fn loading_covers(&self) -> bool {
        self.thumbs.busy()
    }
    pub(crate) fn mark_changed(&mut self) {
        self.dirty.get_or_insert_with(Instant::now);
    }
    pub(crate) fn retry_thumbnails(&mut self) {
        self.thumbs.retry();
    }
    fn try_save(&mut self) -> Result<()> {
        atomic_bytes(
            &self.root.join("studio.json"),
            &serde_json::to_vec(&self.s)?,
        )?;
        self.dirty = None;
        Ok(())
    }
    pub fn save_state(&mut self) {
        if let Err(e) = self.try_save() {
            self.dirty = None;
            self.error(format!("Could not save workspace. {e}"));
        }
    }
    pub(crate) fn merge(&mut self, items: Vec<Model>) {
        catalog::merge(&mut self.models, items);
        self.persist_index();
    }
    pub fn switch_project(&mut self, path: PathBuf) {
        if self.s.training.folder == path {
            return;
        }
        let next = self.s.projects.remove(&path).unwrap_or_else(|| {
            let mut t = if self.s.training.folder.as_os_str().is_empty() {
                self.s.training.clone()
            } else {
                let mut t = Training::default();
                t.choose_goal(self.s.training.goal);
                t
            };
            t.folder = path;
            t
        });
        let old = std::mem::replace(&mut self.s.training, next);
        if !old.folder.as_os_str().is_empty() {
            self.s.projects.insert(old.folder.clone(), old);
        }
        self.captions.reset();
        self.dirty = Some(Instant::now());
    }

    pub fn inspect(&mut self) {
        let path = self.s.training.folder.clone();
        self.captions.reset();
        let generation = self.thumbs.clear();
        self.data = None;
        self.analyzing = false;
        self.review = None;
        self.review_epoch = self.review_epoch.wrapping_add(1);
        self.pic = 0;
        self.say("Reviewing training images…");
        self.spawn(move || {
            let result = training::inspect(&path);
            Ok(Msg::Inspected(generation, path, result))
        });
    }
    pub fn pick(&self, what: Pick) {
        self.pick_at(what, None);
    }
    fn pick_at(&self, what: Pick, path: Option<PathBuf>) {
        if self.transfer.is_some() {
            return;
        }
        let save_to_pictures = self.save_to_pictures;
        let busy = self.dialogs.clone();
        self.spawn(move || {
            // Holds the update guard across the native dialog and any file IO.
            let _dialog = busy;
            if path.is_none()
                && save_to_pictures
                && let Pick::Export(src, format) = &what
            {
                let dirs =
                    directories::UserDirs::new().context("Could not find your Pictures folder.")?;
                let pictures = dirs
                    .picture_dir()
                    .map(Path::to_owned)
                    .unwrap_or_else(|| dirs.home_dir().join("Pictures"));
                let path = format.save_copy(src, &pictures.join("BNO"))?;
                return Ok(Msg::Exported(path));
            }
            let fallback = path.is_some();
            let chosen = path.or_else(|| {
                let d = rfd::FileDialog::new();
                match &what {
                    Pick::Folder
                    | Pick::DetectorFolder
                    | Pick::Dataset
                    | Pick::WelcomeFolder
                    | Pick::Storage
                    | Pick::DetailFile(_, DetailSlot::Directory) => d.pick_folder(),
                    Pick::Init
                    | Pick::Mask
                    | Pick::ControlImage
                    | Pick::DetailFile(_, DetailSlot::Guide) => d
                        .add_filter("Image", &["png", "jpg", "jpeg", "webp"])
                        .pick_file(),
                    Pick::CharacterProfile(_) => d
                        .set_title("Choose a BNO character profile")
                        .add_filter("BNO character", &["bno-character"])
                        .pick_file(),
                    Pick::CharacterAdapter(_) => d
                        .set_title("Choose IP-Adapter Classic SDXL ViT-H")
                        .add_filter("SafeTensors", &["safetensors"])
                        .pick_file(),
                    Pick::TrainingCheckpoint(_)
                    | Pick::Match(_)
                    | Pick::ControlModel(_)
                    | Pick::DetailFile(_, DetailSlot::Network)
                    | Pick::Upscaler => d.add_filter("SafeTensors", &["safetensors"]).pick_file(),
                    Pick::DetailFile(_, DetailSlot::Detector | DetailSlot::RestoreDetector)
                    | Pick::Detector => d
                        .add_filter("YOLO detector", &["safetensors", "onnx"])
                        .pick_file(),
                    Pick::DetailFile(..) => {
                        d.add_filter("Model", &["safetensors", "gguf"]).pick_file()
                    }
                    Pick::Renderer | Pick::Trainer => d
                        .set_title("Choose a trusted local engine executable")
                        .pick_file(),
                    Pick::Export(_, format) => d
                        .set_file_name(format!("Bop Not Slop.{}", format.extensions()[0]))
                        .add_filter(format.label(), format.extensions())
                        .save_file(),
                    Pick::TaggedPng(..) => d
                        .set_file_name("Bop Not Slop.png")
                        .add_filter("PNG", &["png"])
                        .save_file(),
                    Pick::LoadRecipe => d.add_filter("Recipe or PNG", &["json", "png"]).pick_file(),
                    Pick::SaveRecipe(_) => d
                        .set_file_name("recipe.json")
                        .add_filter("Recipe", &["json"])
                        .save_file(),
                    Pick::Kohya(_) => d
                        .set_file_name("dataset.toml")
                        .add_filter("Dataset", &["toml"])
                        .save_file(),
                    _ => d.add_filter("Model", &["safetensors", "gguf"]).pick_file(),
                }
            });
            if let Some(p) = chosen {
                if fallback {
                    browse::validate(&what, &p)?;
                }
                match &what {
                    Pick::Export(src, format) => {
                        let p = format.save(src, &p)?;
                        return Ok(Msg::Exported(p));
                    }
                    Pick::TaggedPng(src, recipe) => {
                        let p = Format::Png.destination(src, &p)?;
                        let data = bop_not_slop::recipe::png::export(src, recipe)?;
                        atomic_bytes(&p, &data)?;
                        return Ok(Msg::Exported(p));
                    }
                    Pick::SaveRecipe(body) => {
                        atomic_bytes(&p, body)?;
                        return Ok(Msg::Note(format!("Saved {}", p.display())));
                    }
                    Pick::LoadRecipe
                        if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) =>
                    {
                        let image = bop_not_slop::recipe::png::Imported::read(&p)?
                            .context("No BNO or Forge parameters found in this PNG.")?;
                        return Ok(Msg::ImageRecipe(None, Box::new(image)));
                    }
                    Pick::LoadRecipe => return Ok(Msg::Recipe(Box::new(Recipe::read(&p)?))),
                    Pick::TrainingCheckpoint(project) => {
                        let model = catalog::scan(&p)?.pop().context("No checkpoint found")?;
                        return Ok(Msg::TrainingCheckpoint(project.clone(), Box::new(model)));
                    }
                    Pick::Match(remote) => {
                        let model = catalog::attach_file(remote, &p)?;
                        return Ok(Msg::Linked(remote.id().to_owned(), Box::new(model)));
                    }
                    Pick::Kohya(t) => {
                        training::export_kohya(t, &p)?;
                        return Ok(Msg::Note(format!("Saved {}", p.display())));
                    }
                    _ => return Ok(Msg::Selected(what, p)),
                }
            }
            if cfg!(target_os = "linux") {
                return Ok(Msg::Browse(what));
            }
            Ok(Msg::Note(String::new()))
        });
    }
    pub fn selected(&mut self, what: Pick, path: PathBuf) {
        if matches!(what, Pick::CharacterProfile(_) | Pick::CharacterAdapter(_))
            && !self.reference_available(&self.s.gen_settings.model)
        {
            return;
        }
        let g = &mut self.s.gen_settings;
        match what {
            Pick::File | Pick::Folder => self.scan_models(vec![path]),
            Pick::Storage => self.set_storage(path.join("BNO")),
            Pick::WelcomeFolder => self.welcome.add(filename(&path), path, true),
            Pick::Renderer => self.s.workers.renderer = path,
            Pick::Trainer => self.s.workers.trainer = path,
            Pick::Dataset => {
                self.switch_project(path);
                self.inspect();
            }
            Pick::Resume => {
                self.s.training.follow_create = false;
                self.s.training.resume = Some(path);
            }
            Pick::Init => {
                self.embedded = None;
                g.init = Some(path);
                g.mask = None;
                self.boxes.clear();
                self.show_source = true;
            }
            Pick::Mask => {
                g.mask = Some(path);
                self.boxes.clear();
            }
            Pick::Vae => g.vae = Some(path),
            Pick::ClipL => g.clip_l = Some(path),
            Pick::ClipG => g.clip_g = Some(path),
            Pick::T5 => g.t5xxl = Some(path),
            Pick::Llm => g.llm = Some(path),
            Pick::Detector => self.s.detector = Some(path),
            Pick::DetectorFolder => self.scan_detectors(Some(path)),
            // File dialogs run off-thread. Discard selections for a model or
            // profile that has since been replaced or cleared.
            Pick::CharacterProfile(model) if model == g.model => {
                g.character.get_or_insert_with(Default::default).profile = path;
                self.live.cancel();
            }
            Pick::CharacterAdapter(profile) => {
                if let Some(c) = &mut g.character
                    && c.profile == profile
                {
                    c.adapter = path;
                }
            }
            Pick::ControlModel(family) => {
                g.effects.control_family = family;
                g.effects.control_model = Some(path);
            }
            Pick::ControlImage => g.effects.control_image = Some(path),
            Pick::DetailFile(i, slot) => g.effects.select_detail_file(i, slot, path),
            Pick::Upscaler => g.effects.upscaler_model = Some(path),
            _ => (),
        }
        self.dirty = Some(Instant::now());
    }
    pub fn use_model(&mut self, m: &Model) {
        let Some(path) = &m.path else { return };
        let g = &mut self.s.gen_settings;
        if m.kind == Kind::Lora {
            if !g.loras.iter().any(|l| l.path == *path) {
                if g.loras.len() >= 32 {
                    self.error("Remove a LoRA before adding another. The stack holds 32.");
                    return;
                }
                g.loras.push(Lora {
                    path: path.clone(),
                    weight: 0.8,
                });
            }
        } else if m.kind == Kind::Checkpoint {
            crate::presets::choose_checkpoint(g, m, &self.models);
        } else {
            self.error("This file is not recognized as a checkpoint or LoRA.");
            return;
        }
        self.s.page = Page::Create;
        self.mark_changed();
        self.say(format!("Added {} to Create", m.name));
    }
    pub(crate) fn enqueue_detail(&mut self, name: String, index: usize, slot: DetailSlot) {
        let mut job = Job::new(Task::Weight(name), &self.s.jobs);
        job.detail_target = Some((index, slot));
        self.live.cancel();
        self.say(format!("Queued {}", job.task.title()));
        self.s.jobs.push(job);
        self.save_state();
        self.ctx.request_repaint();
    }
    pub fn enqueue(&mut self, mut task: Task) {
        if let Task::Generate(g, _) = &task
            && g.character.is_some()
            && !self.reference_available(&g.model)
        {
            self.error("This previous job used an unavailable reference. Open the image in History to start a new branch.");
            return;
        }
        if let Task::Train(t) = &mut task {
            t.follow_create = false;
        }
        self.live.cancel();
        let mut job = Job::new(task, &self.s.jobs);
        if let Task::Download(m) = &job.task
            && let Some(root) = &self.s.model_root
        {
            job.model_directory = Some(starter::directory(root, m.kind));
        }
        self.say(format!("Queued {}", job.task.title()));
        self.s.jobs.push(job);
        self.save_state();
        self.ctx.request_repaint();
    }
    pub fn source_token(&self, src: &str) -> Option<String> {
        let idx = match src {
            "Civitai" => 0,
            "Civitai.red" => 1,
            _ => return None,
        };
        let s = self.tokens[idx].trim();
        (!s.is_empty()).then(|| s.to_string())
    }
    pub(crate) fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::ModelTrashed(result) => self.finish_removal(result),
            Msg::DetectorIndex(files) => self.detectors_loaded(files),
            Msg::Browse(what) => self.start_browse(what),
            Msg::Entries(id, entries) => self.receive_entries(id, entries),
            Msg::Exported(path) => {
                self.say(format!("Exported {}", path.display()));
                self.exported = Some(path);
            }
            Msg::Picks(id, result) => self.receive_picks(id, result),
            Msg::StorageFree(path, free) => self.receive_space(path, free),
            Msg::UpdateChecked(result) => {
                self.checking_updates = false;
                self.s.updates.record(stamp(), result);
                self.ctx.request_repaint();
                self.save_state();
            }
            Msg::Recipe(r) => self.handle(Msg::ImageRecipe(
                None,
                Box::new(bop_not_slop::recipe::png::Imported::Native(r)),
            )),
            Msg::ImageRecipe(Some(path), recipe) => {
                if self.s.gen_settings.init.as_ref() == Some(&path) {
                    self.embedded = Some((path, recipe));
                }
            }
            Msg::ImageRecipe(None, r) => match r.resolve(&self.models) {
                Ok((mut g, note)) => {
                    let old = &self.s.gen_settings;
                    g.threads = old.threads;
                    g.vram_gb = old.vram_gb;
                    g.backend = old.backend.clone();
                    g.low_memory = old.low_memory;
                    self.s.snapshot = Some(std::mem::replace(&mut self.s.gen_settings, g));
                    self.boxes.clear();
                    self.embedded = None;
                    self.show_source = false;
                    self.s.page = Page::Create;
                    self.s.parent = None;
                    self.say(note);
                }
                Err(e) => self.error(format!("{e:#}")),
            },
            Msg::Note(s) => self.say(s),
            Msg::Error(s) => self.error(s),
            Msg::Hardware(s, v, ram) => {
                self.available_ram = ram;
                self.hardware = s;
                self.vram = v;
            }
            Msg::Detected(path, regions) => {
                if self.s.gen_settings.init.as_ref() == Some(&path) {
                    self.say(format!(
                        "{} regions found. Drag on the image to add a region.",
                        regions.len()
                    ));
                    self.boxes = regions;
                    self.s.gen_settings.mask = None;
                    self.show_source = true;
                }
            }
            Msg::IndexSaved(revision, result) => self.saved_index(revision, result),
            Msg::Loaded(Err(error)) => {
                self.index_issue = Some(format!(
                    "Library unavailable. New imports are temporary. {error:#}"
                ));
                // Leave the user's unreadable cache untouched. Feed and in-memory
                // imports can still operate independently for this session.
                if self.s.page == Page::Discover {
                    self.start_discovery();
                }
            }
            Msg::Loaded(Ok((items, notice))) => {
                self.index_issue = None;
                if let Some(note) = notice {
                    self.say(note);
                }
                // update() starts network work after the first paint. A fast
                // cache read can be the final wakeup on a quiet desktop.
                self.ctx.request_repaint();
                if self.models.is_empty() {
                    self.models = items;
                    self.cache_ready = true;
                } else {
                    self.cache_ready = true;
                    let fresh = std::mem::replace(&mut self.models, items);
                    self.merge(fresh);
                }
            }
            Msg::Selected(p, path) => self.selected(p, path),
            Msg::FileChecked(slot, generation, result) => {
                self.files.accept(slot, generation, result)
            }
            Msg::SpeedInputs(request, ready) => self.checked_inputs(request, ready),
            Msg::Suggested(paths) => {
                for (label, path) in paths {
                    self.welcome.add(label, path, false);
                }
            }
            Msg::Scanned(items, origin, file, failures) => {
                self.scans = self.scans.saturating_sub(1);
                if items.is_empty() {
                    self.error(if failures.is_empty() {
                        "No models found. Choose a folder with .safetensors or .gguf files.".into()
                    } else {
                        failures.join("\n")
                    });
                    return;
                }
                let bases = items.iter().filter(|m| m.kind == Kind::Checkpoint).count();
                let loras = items.iter().filter(|m| m.kind == Kind::Lora).count();
                let target = if origin == Page::Create && self.s.page == origin {
                    if file {
                        items.first()
                    } else if bases == 1 && self.s.gen_settings.model.as_os_str().is_empty() {
                        items.iter().find(|m| m.kind == Kind::Checkpoint)
                    } else {
                        None
                    }
                } else {
                    None
                }
                .and_then(|m| m.path.clone());
                if origin != Page::Create && self.s.page == origin {
                    if let Some(first) = items.first() {
                        self.s.selected = first.id().into();
                    }
                    self.s.page = Page::Library;
                    self.clear_filters();
                }
                let base_label = if bases == 1 {
                    "base model"
                } else {
                    "base models"
                };
                let lora_label = if loras == 1 { "LoRA" } else { "LoRAs" };
                self.say(format!(
                    "Indexed in place · {bases} {base_label} · {loras} {lora_label}"
                ));
                self.merge(items);
                self.mark_changed();
                if self.failed {
                    return;
                }
                if let Some(path) = target
                    && let Some(m) = self
                        .models
                        .iter()
                        .find(|m| m.path.as_ref() == Some(&path))
                        .cloned()
                {
                    self.use_model(&m);
                    if !file && !self.failed {
                        self.say(format!(
                            "Selected {} · {loras} {lora_label} indexed",
                            m.name
                        ));
                    }
                } else if bases == 0 && loras == 0 {
                    self.error("No base models or LoRAs found. Choose a folder with .safetensors or .gguf files.");
                } else if bases == 0 && self.s.gen_settings.model.as_os_str().is_empty() {
                    self.say(format!(
                        "Indexed {loras} {lora_label} · Add a base model in Create."
                    ));
                }
                if !failures.is_empty() {
                    self.note = format!("{} · {}", self.note, failures.join("\n"));
                    self.warning = !self.failed;
                }
            }
            Msg::Hits(serial, source, result) => self.receive_catalog(serial, source, result),
            Msg::Linked(id, file) => {
                if file.path.is_some() {
                    self.s.discovery.library.insert(id.clone());
                    self.merge(vec![*file]);
                    self.s.selected = id;
                    self.save_state();
                    self.say("File linked. Use in Create is ready.");
                }
            }
            Msg::Review(epoch, review) => {
                if epoch == self.review_epoch {
                    self.review = Some(review);
                    self.analyzing = false;
                }
            }
            Msg::SampleReview(notes) => {
                for (id, note) in notes {
                    if let Some(job) = self.s.jobs.iter_mut().find(|j| j.id == id) {
                        job.note = note;
                    }
                }
                self.mark_changed();
            }
            Msg::TrainingCheckpoint(folder, model) => self.picked_training_base(folder, *model),
            Msg::Inspected(generation, path, result) => {
                if self.thumbs.current(generation) && self.s.training.folder == path {
                    match result {
                        Ok(set) => {
                            self.say(format!("{} usable images", set.samples.len()));
                            self.data = Some(set);
                        }
                        Err(e) => self.error(format!("{e:#}")),
                    }
                }
            }
            Msg::Texture(generation, key, result) => {
                if self.thumbs.current(generation)
                    && !key.starts_with("remote/")
                    && let Err(e) = &result
                {
                    self.error(format!("Preview unavailable. {e}"));
                }
                self.thumbs.complete(generation, key, || {
                    result.ok().map(|img| {
                        self.ctx
                            .load_texture("preview", img, TextureOptions::LINEAR)
                    })
                });
            }
        }
    }
    pub fn check_updates(&mut self) {
        if !self.checking_updates {
            self.checking_updates = true;
            self.dismiss_update = false;
            self.spawn(|| Ok(Msg::UpdateChecked(bop_not_slop::updates::check())));
        }
    }
    pub fn installing(&self, trainer: bool) -> bool {
        self.s.jobs.iter().rev().any(|j| {
            matches!(j.status, Status::Running | Status::Waiting)
                && match j.task {
                    Task::AutoRenderer | Task::Renderer(_) => !trainer,
                    Task::AutoTrainer | Task::Trainer(_) => trainer,
                    _ => false,
                }
        })
    }
    fn start_services(&mut self) {
        if !self.s.setup_attempted || !self.s.trainer_v2_checked {
            let mut plan = if self.s.setup_attempted {
                Vec::new()
            } else {
                bop_not_slop::bootstrap::plan(&self.s.workers)
                    .into_iter()
                    .filter(|task| matches!(task, Task::AutoRenderer))
                    .collect()
            };
            if !self.s.trainer_v2_checked
                && training::previous_managed(&self.root, &self.s.workers.trainer)
            {
                plan.push(Task::AutoTrainer);
            }
            self.s.setup_attempted = true;
            self.s.trainer_v2_checked = true;
            if self.installing(true) {
                plan.retain(|t| !matches!(t, Task::AutoTrainer));
            }
            if self.installing(false) {
                plan.retain(|t| !matches!(t, Task::AutoRenderer));
            }
            for task in plan {
                let job = Job::new(task, &self.s.jobs);
                self.s.jobs.push(job);
            }
            self.save_state();
            self.ctx.request_repaint();
        }
        if !self.checking_updates
            && let Some(wait) = self.s.updates.next_check(stamp())
        {
            if wait.is_zero() {
                self.check_updates();
            } else {
                self.ctx
                    .request_repaint_after(wait.min(Duration::from_secs(3600)));
            }
        }
    }
    fn tick(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            self.handle(m);
        }
        if let Some(active) = &mut self.active {
            self.ctx.request_repaint_after(Duration::from_millis(150));
            if let Some(frame) = active
                .previews
                .as_ref()
                .and_then(bop_not_slop::generation::StepPreviews::take)
            {
                let size = [frame.width() as usize, frame.height() as usize];
                let image = ColorImage::from_rgb(size, frame.as_raw());
                if let Some(texture) = &mut self.step_texture {
                    texture.set(image, TextureOptions::LINEAR);
                } else {
                    self.step_texture = Some(self.ctx.load_texture(
                        "Sampling preview",
                        image,
                        TextureOptions::LINEAR,
                    ));
                }
            }
            let result = loop {
                match active.rx.try_recv() {
                    Ok(bop_not_slop::runtime::Event::Saving) => {
                        active.saving = true;
                        active.remaining = None;
                    }
                    Ok(bop_not_slop::runtime::Event::BaseCopy(n, total)) => {
                        active.copying_base = true;
                        active.remaining = None;
                        active.progress = (n, total);
                    }
                    Ok(bop_not_slop::runtime::Event::Progress(x, y, remaining)) => {
                        active.saving = false;
                        active.copying_base = false;
                        active.progress = (x, y);
                        active.remaining = remaining;
                    }
                    Ok(bop_not_slop::runtime::Event::Finished(result, ms)) => {
                        break Some((result, ms));
                    }
                    Err(mpsc::TryRecvError::Empty) => break None,
                    Err(_) => {
                        break Some((
                            Err(anyhow::anyhow!(
                                "Worker stopped unexpectedly. Retry this job."
                            )),
                            0,
                        ));
                    }
                }
            };
            if let Some((result, ms)) = result {
                let id = active.id;
                let cancelled = active.cancel.load(Ordering::Relaxed);
                self.active = None;
                self.step_texture = None;
                let job = self.s.jobs.iter_mut().find(|j| j.id == id).unwrap();
                job.millis = ms;
                match result {
                    Ok(c) => {
                        job.status = Status::Done;
                        job.output = Some(c.output.clone());
                        let task = job.task.clone();
                        let detail_target = job.detail_target;
                        let mut note = format!(
                            "Completed  ·  {}  ·  {:.2} s",
                            task.title(),
                            ms as f64 / 1000.
                        );
                        if let Some(m) = c.models.first() {
                            self.s.selected = m.id().into();
                        }
                        if !c.models.is_empty() {
                            self.merge(c.models);
                        }
                        match task {
                            Task::Generate(_, Some(parent)) if self.check_samples(parent) => {
                                note = "Sample ready in Train and History.".into();
                            }
                            Task::Generate(_, _) => {
                                self.s.viewing = Some(id);
                                self.show_source = false;
                                self.s.parent = Some(id);
                            }
                            Task::Weight(name) => {
                                if name.starts_with("SDXS") {
                                    let g = &mut self.s.gen_settings;
                                    if g.model.as_os_str().is_empty() {
                                        g.model = c.output;
                                        g.sdxs_defaults();
                                    }
                                } else if name.starts_with("Anima · ") {
                                    self.recheck(Slot::Model);
                                    note = format!("{name} verified. BNO will use it for split Anima models.");
                                } else if name.starts_with("LCM") {
                                    note = format!("{name} verified. Enable it in Live Canvas.");
                                } else if name.starts_with("RealESRGAN")
                                    || name.starts_with("Canny")
                                    || name.starts_with("IP-Adapter")
                                {
                                    note = format!("{name} verified. Enable it in Create.");
                                } else {
                                    let e = &mut self.s.gen_settings.effects;
                                    if let Some((i, slot @ (DetailSlot::Detector|DetailSlot::RestoreDetector)))=detail_target {
                                        // A slow download must not overwrite a newer user selection.
                                        if e.detail && e.passes.get(i).is_some_and(|p|match slot {
                                            DetailSlot::Detector=>p.detector.is_none(),
                                            DetailSlot::RestoreDetector=>p.restore_detector.is_none(),
                                            _=>false
                                        }) {
                                            e.select_detail_file(i,slot,c.output.clone());
                                        } else {
                                            note=format!("{name} ready in ADetailer. Your selection is unchanged.");
                                        }
                                    } else if e.detail && let Some(p)=e.passes.iter_mut().find(|p|p.enabled&&p.detector.is_none()) {
                                        p.detector=Some(c.output.clone());
                                        p.hd=false;
                                    }
                                    self.s.detector = Some(c.output);
                                }
                            }
                            Task::AutoRenderer => {
                                if self.s.workers.renderer.as_os_str().is_empty() {
                                    self.s.workers.renderer = c.output;
                                }
                                note = "Image engine verified and ready.".into();
                            }
                            Task::AutoTrainer => {
                                if self.s.workers.trainer.as_os_str().is_empty()
                                    || training::previous_managed(
                                        &self.root,
                                        &self.s.workers.trainer,
                                    )
                                {
                                    self.s.workers.trainer = c.output;
                                }
                                note = "Trainer ready.".into();
                            }
                            Task::Renderer(_) => self.s.workers.renderer = c.output,
                            Task::Trainer(_) => self.s.workers.trainer = c.output,
                            Task::Tagger => note = "Local tags ready in Train.".into(),
                            Task::Vision => note = "Detailed captions ready in Train.".into(),
                            Task::TrainingBase => {
                                note =
                                    "SD 1.5 training files ready. Select SD 1.5 in Train.".into();
                            }
                            Task::Train(t) => {
                                let n = self.schedule_samples(id, &t, &c.output);
                                note = if n == 0 {
                                    "Training complete. Use your LoRA from Queue.".into()
                                } else {
                                    format!("LoRA ready · {n} samples queued")
                                }
                            }
                            Task::Download(_) => {
                                note =
                                    "Model installed. Choose Use in Create from Queue or the model card."
                                        .into()
                            }
                        }
                        self.say(note);
                    }
                    Err(e) => {
                        if cancelled {
                            job.status = Status::Cancelled;
                            job.note = "Cancelled".into();
                        } else {
                            job.fail(&e, &self.models);
                        }
                        let batch = job.batch;
                        let note = job.note.clone();
                        if let Task::Generate(_, Some(parent)) = job.task {
                            self.check_samples(parent);
                        }
                        if let Some(batch) = batch {
                            self.cancel_pending_batch(batch.id);
                        }
                        if cancelled {
                            self.say(note);
                        } else {
                            self.error(note);
                        }
                    }
                }
                self.save_state();
            }
        }
        self.check_starter_install();
        if !self.removal.as_ref().is_some_and(|r| r.pending)
            && self.active.is_none()
            && !self.benchmark.busy()
            && !self.captions.busy()
            && let Some(i) = self.s.jobs.iter().position(|j| j.status == Status::Waiting)
        {
            self.s.jobs[i].status = Status::Running;
            self.save_state();
            let job = &self.s.jobs[i];
            let token = match &job.task {
                Task::Download(m) => self.source_token(&m.source),
                _ => None,
            };
            let ctx = self.ctx.clone();
            self.active = Some(Active::start_with_previews(
                job,
                self.root.clone(),
                self.s.workers.clone(),
                token,
                !self.s.hide_step_previews,
                move || ctx.request_repaint(),
            ));
        }
        if let Some(d) = self.dirty {
            if d.elapsed() > Duration::from_millis(450) {
                self.save_state();
            } else {
                self.ctx.request_repaint_after(Duration::from_millis(460));
            }
        }
    }

    pub fn draw(&mut self, ctx: &Context) {
        self.update_captions();
        self.tick();
        self.check_files();
        self.live_tick();
        self.variation_requested = false;
        if self.removal.is_none()
            && !self.welcome.open
            && !self.benchmark.is_open()
            && self.transfer.is_none()
            && self.retry_review.is_none()
            && self.embedded.is_none()
            && self.browse.is_none()
            && self.variations.is_none()
            && std::sync::Arc::strong_count(&self.dialogs) == 1
            && !Popup::is_any_open(ctx)
        {
            if self.s.page == Page::Create {
                self.variation_requested =
                    ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::G));
                if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Enter)) {
                    self.submit();
                }
            }
            if (self.s.page == Page::History || self.s.page == Page::Create && !self.show_source)
                && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::S))
            {
                let id = if self.s.page == Page::History {
                    self.history_selection
                } else {
                    self.s.viewing
                };
                if let Some(p) = self
                    .s
                    .jobs
                    .iter()
                    .find(|j| Some(j.id) == id)
                    .and_then(|j| j.output.clone())
                {
                    self.pick(Pick::Export(p, Format::Png));
                }
            }
        }
        if ctx.input(|i| {
            i.pointer.any_released()
                || i.events.iter().any(|e| {
                    matches!(
                        e,
                        eframe::egui::Event::Text(_)
                            | eframe::egui::Event::Key { .. }
                            | eframe::egui::Event::Paste(_)
                    )
                })
        }) {
            self.dirty.get_or_insert_with(Instant::now);
        }
        let drop = ctx.input(|i| {
            if self.transfer.is_some() || self.removal.is_some() || self.benchmark.busy() {
                return vec![];
            }
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect::<Vec<_>>()
        });
        for path in drop.into_iter().take(12) {
            if self.welcome.open && path.is_dir() {
                self.selected(Pick::WelcomeFolder, path);
                continue;
            }
            self.welcome.open = false;
            let ext = path
                .extension()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            let pick = if self.s.page == Page::Train && path.is_dir() {
                Pick::Dataset
            } else if matches!(&*ext, "png" | "jpg" | "jpeg" | "webp") {
                self.s.page = Page::Create;
                Pick::Init
            } else {
                Pick::File
            };
            if ext == "png" {
                let png = path.clone();
                self.spawn(move || {
                    Ok(match bop_not_slop::recipe::png::Imported::read(&png) {
                        Ok(Some(data)) => Msg::ImageRecipe(Some(png), Box::new(data)),
                        _ => Msg::Note(String::new()),
                    })
                });
            } else if ext == "json" {
                self.spawn(move || Ok(Msg::Recipe(Box::new(Recipe::read(&path)?))));
                continue;
            }
            self.selected(pick, path);
        }
        let col = accent(self.s.view.theme);
        if ctx.style().visuals.selection.stroke.color != col {
            ctx.style_mut(|s| {
                s.visuals.selection.stroke = Stroke::new(1., col);
                s.visuals.selection.bg_fill = col.gamma_multiply(0.22);
                s.visuals.hyperlink_color = col;
            });
        }
        self.sky.background(ctx, self.s.view.theme);
        let compact = ctx.screen_rect().width() < 1180.;
        TopBottomPanel::top("nav")
            .frame(Frame::new().inner_margin(Margin::symmetric(if compact { 9 } else { 16 }, 11)))
            .show_separator_line(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = if compact { 4. } else { 8. };
                    crate::window::drag_region(ui);
                    crate::fox::brand(
                        ui,
                        compact,
                        self.active.is_some() || self.captions.busy(),
                        self.s.view.reduced,
                        col,
                    );
                    for page in [
                        Page::Discover,
                        Page::Library,
                        Page::Create,
                        Page::Train,
                        Page::History,
                        Page::Queue,
                        Page::Setup,
                    ] {
                        let nav = pill(ui, &format!("{page:?}"), self.s.page == page, col);
                        let nav = match page {
                            Page::Discover => nav.on_hover_text("Find and download models online"),
                            Page::Library => nav.on_hover_text("Your files and saved models"),
                            _ => nav,
                        };
                        if nav.clicked() {
                            self.remember_filters();
                            if page == Page::Train
                                && self.data.is_none()
                                && !self.s.training.folder.as_os_str().is_empty()
                            {
                                self.inspect();
                            }
                            if self.s.page != page && matches!(page, Page::Discover | Page::Library)
                            {
                                self.restore_filters(page);
                            }
                            self.s.page = page;
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        crate::window::controls(ui, compact);
                        if let Some(a) = &self.active {
                            let (n, d) = a.progress;
                            let label =
                                if a.saving {
                                    "Saving…".into()
                                } else if n == d
                                    && d > 0
                                    && self.s.jobs.iter().any(|j| {
                                        j.id == a.id && matches!(j.task, Task::Generate(..))
                                    })
                                {
                                    "Finishing…".into()
                                } else if a.copying_base {
                                    format!("Copying · {}%", n.saturating_mul(100) / d.max(1))
                                } else if d == 0 {
                                    "Working…".into()
                                } else {
                                    format!("{:.0}%", n as f64 * 100. / d as f64)
                                };
                            if pill(ui, &label, true, col).clicked() {
                                self.s.page = Page::Queue;
                            }
                        } else if Icon::Import
                            .pill(ui, "Import", false, col)
                            .on_hover_text("Add a checkpoint or LoRA")
                            .clicked()
                        {
                            self.pick(Pick::File);
                        }
                    });
                });
            });
        if !self.dismiss_update
            && let Some(tag) = self.s.updates.available().map(str::to_owned)
        {
            TopBottomPanel::top("release")
                .frame(
                    Frame::new()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(18, 6)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(col, format!("Bop Not Slop {tag} is available"));
                        self.update_button(ui);
                        if ui.small_button("Later").clicked() {
                            self.dismiss_update = true;
                        }
                    });
                });
        }
        let preparing = self
            .active
            .as_ref()
            .and_then(|a| self.s.jobs.iter().rev().find(|j| j.id == a.id))
            .and_then(|j| match j.task {
                Task::AutoRenderer => Some("Preparing the image engine…"),
                Task::AutoTrainer => Some("Getting the LoRA trainer…"),
                _ => None,
            });
        if let Some(problem) = self.index_issue.clone() {
            TopBottomPanel::bottom("library status").show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Retry library").clicked() {
                        if self.cache_ready {
                            self.persist_index();
                        } else {
                            self.load_index();
                        }
                    }
                    ui.add(
                        Label::new(RichText::new(&problem).color(Color32::LIGHT_RED)).truncate(),
                    )
                    .on_hover_text(problem);
                });
            });
        }
        {
            TopBottomPanel::bottom("notice")
                .exact_height(40.)
                .frame(
                    Frame::new()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(18, 7)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(dir) = self.exported.as_deref().and_then(Path::parent)
                            && ui.button("Show folder").clicked()
                        {
                            self.open(dir.to_owned());
                        }
                        let failed_job = self.failed
                            && self.s.page != Page::Queue
                            && self
                                .s
                                .jobs
                                .iter()
                                .rev()
                                .any(|j| j.status == Status::Failed && j.note == self.note);
                        if (preparing.is_some() || failed_job) && ui.button("View queue").clicked()
                        {
                            self.s.page = Page::Queue;
                        }
                        if !self.note.is_empty() && Icon::Close.button(ui, "Dismiss").clicked() {
                            self.say("");
                        }
                        let text = if self.failed || self.warning || self.exported.is_some() {
                            &self.note
                        } else {
                            preparing.unwrap_or(&self.note)
                        };
                        ui.add(
                            Label::new(RichText::new(text).color(if self.failed {
                                Color32::LIGHT_RED
                            } else if self.warning {
                                Color32::from_rgb(255, 196, 107)
                            } else {
                                col
                            }))
                            .truncate(),
                        )
                        .on_hover_text(&self.note);
                    });
                });
        }
        if !matches!(self.s.page, Page::Discover | Page::Library)
            || self.welcome.open
            || self.transfer.is_some()
            || self.benchmark.is_open()
        {
            self.browser.due = None;
        }
        match self.s.page {
            Page::Discover | Page::Library => self.discover(ctx),
            Page::Create => self.create(ctx),
            Page::Train => self.train(ctx),
            Page::Setup => self.settings(ctx),
            Page::History => self.history(ctx),
            Page::Queue => self.queue(ctx),
        }
        crate::window::resize(ctx);
        self.variation_window(ctx);
        self.welcome_card(ctx);
        self.speed_offer(ctx);
        self.speed_test_dialog(ctx);
        self.update_dialog(ctx);
        self.browse_dialog(ctx);
        self.removal_dialog(ctx);
        if self.elapsed == 0. {
            self.elapsed = self.start.elapsed().as_secs_f32() * 1e3;
        }
    }
}
impl eframe::App for Studio {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        self.first_launch();
        // Draw the first frame before scheduling network and installer work.
        if self.elapsed > 0.0 {
            self.start_services();
            if self.s.page == Page::Discover && self.cache_ready {
                self.start_discovery();
            }
        } else {
            ctx.request_repaint();
        }
        self.draw(ctx);
    }
    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        self.benchmark.shutdown();
        self.live.shutdown();
        if let Some(a) = &self.active {
            a.cancel.store(true, Ordering::Relaxed);
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(1) {
                if !matches!(
                    a.rx.recv_timeout(Duration::from_millis(130)),
                    Ok(bop_not_slop::runtime::Event::Saving
                        | bop_not_slop::runtime::Event::Progress(..)
                        | bop_not_slop::runtime::Event::BaseCopy(..))
                ) {
                    break;
                }
            }
        }
        bop_not_slop::generation::persistent::release();
        self.save_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn spin(app: &mut Studio, until: impl Fn(&Studio) -> bool) -> Result<()> {
        let start = Instant::now();
        while !until(app) {
            app.tick();
            anyhow::ensure!(
                start.elapsed() < Duration::from_secs(180),
                "Timeout: {}",
                app.note
            );
            thread::sleep(Duration::from_millis(15));
        }
        Ok(())
    }
    #[test]
    #[ignore = "Fetch both published components, validate first launch and reopen without setup"]
    fn live_first_run() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().to_owned();
        let mut app = Studio::new(&Context::default(), root.clone(), Instant::now())?;
        app.s.updates.automatic = false;
        app.start_services();
        assert!(app.installing(false) && !app.installing(true));
        app.enqueue(Task::AutoTrainer);
        spin(&mut app, |a| !a.installing(false) && !a.installing(true))?;
        for job in &app.s.jobs {
            anyhow::ensure!(job.status == Status::Done, "{}", job.note);
        }
        let workers = app.s.workers.clone();
        assert!(workers.trainer.is_file() && workers.renderer.is_file());
        if cfg!(target_arch = "x86_64") {
            assert!(training::studio_worker(&workers.trainer));
        }
        drop(app);
        let mut app = Studio::new(&Context::default(), root, Instant::now())?;
        app.start_services();
        assert!(!app.installing(true) && !app.installing(false));
        assert_eq!(app.s.workers.trainer, workers.trainer);
        assert_eq!(app.s.workers.renderer, workers.renderer);
        assert_eq!(app.s.jobs.len(), 2);
        Ok(())
    }
    #[test]
    fn switch_and_reopen_projects_preserves_captions_and_goal() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().to_owned();
        let first = root.join("Foxes");
        let second = root.join("Inks");
        let sample = first.join("a.png");
        let mut app = Studio::new(&Context::default(), root.clone(), Instant::now())?;
        app.s.training.choose_goal(training::Goal::Character);
        app.switch_project(first.clone());
        assert_eq!(app.s.training.goal, training::Goal::Character);
        app.s
            .training
            .edits
            .insert(sample.clone(), "blue coat".into());
        app.s.training.approved.insert(sample.clone());
        app.switch_project(second.clone());
        app.s.training.choose_goal(training::Goal::Style);
        assert!(app.s.training.edits.is_empty());
        assert!(app.s.training.approved.is_empty());
        app.save_state();
        drop(app);
        let mut app = Studio::new(&Context::default(), root, Instant::now())?;
        assert_eq!(app.s.training.folder, second);
        app.switch_project(first);
        assert_eq!(app.s.training.edits[&sample], "blue coat");
        assert!(app.s.training.approved.contains(&sample));
        assert_eq!(app.s.training.goal, training::Goal::Character);
        Ok(())
    }
    #[test]
    #[cfg(any(
        all(windows, target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")
    ))]
    fn upgrade_preserves_projects_and_respects_custom_trainers() -> Result<()> {
        for managed in [true, false] {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join(if !managed {
                "custom/bop-trainer"
            } else if cfg!(windows) {
                "engines/trainer-b40237c8c41cc14a/bop-trainer.exe"
            } else {
                "engines/trainer-ed7066ddcfc9c427/bop-trainer"
            });
            let state = serde_json::json!({
                "setup_attempted":true, "updates":{"automatic":false},
                "workers":{"trainer":path, "renderer":"custom-renderer"},
                "training":{"base":"sd15","trigger":"test","repeats":9},
                "gen_settings":{"prompt":"old prompt","seed":23},
                "favorites":["model"]
            });
            fs::write(tmp.path().join("studio.json"), serde_json::to_vec(&state)?)?;
            let open = || Studio::new(&Context::default(), tmp.path().into(), Instant::now());
            let mut app = open()?;
            app.start_services();
            app.start_services();
            assert_eq!(app.s.jobs.len(), usize::from(managed));
            assert!(
                app.s
                    .jobs
                    .iter()
                    .all(|j| matches!(j.task, Task::AutoTrainer))
            );
            assert_eq!(app.s.workers.trainer, path);
            assert_eq!(app.s.workers.renderer, Path::new("custom-renderer"));
            assert_eq!(app.s.gen_settings.prompt, "old prompt");
            assert_eq!(app.s.training.repeats, 9);
            assert!(app.s.favorites.contains("model"));
            drop(app);
            let mut app = open()?;
            app.start_services();
            assert_eq!(app.s.jobs.len(), usize::from(managed));
            assert!(app.s.jobs.iter().all(|j| j.status == Status::Interrupted));
        }
        Ok(())
    }

    #[test]
    fn create_imports_nested_mixed_models_without_redirect_or_bulk_stacking() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let base = tmp
            .path()
            .join("Forge/models/Stable-diffusion/base.safetensors");
        let adapter = tmp.path().join("Forge/models/Lora/ink.safetensors");
        for (path, key) in [
            (&base, "model.diffusion_model.weight"),
            (&adapter, "lora_unet.layer.lora_down.weight"),
        ] {
            fs::create_dir_all(path.parent().unwrap())?;
            let mut header = serde_json::to_vec(&serde_json::json!({
                key: {"dtype":"F32", "shape":[1], "data_offsets":[0,4]}
            }))?;
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(1_f32.to_le_bytes());
            fs::write(path, bytes)?;
        }
        let root = tmp.path().join("studio");
        let mut app = Studio::new(&Context::default(), root.clone(), Instant::now())?;
        app.s.page = Page::Create;
        let folder = tmp.path().join("Forge/models");
        app.scan_models(vec![folder.clone(), folder]);
        spin(&mut app, |a| a.cache_ready && a.scans == 0)?;
        assert_eq!(app.s.page, Page::Create);
        assert_eq!(app.models.len(), 2);
        assert_eq!(app.s.gen_settings.model, base.canonicalize()?);
        assert!(app.s.gen_settings.loras.is_empty());
        app.selected(Pick::File, adapter.clone());
        spin(&mut app, |a| a.scans == 0)?;
        assert_eq!(app.s.gen_settings.loras[0].path, adapter.canonicalize()?);
        app.save_state();
        drop(app);
        let mut app = Studio::new(&Context::default(), root, Instant::now())?;
        spin(&mut app, |a| a.cache_ready)?;
        assert_eq!(app.models.len(), 2);
        assert_eq!(app.s.gen_settings.loras.len(), 1);
        assert_eq!(app.s.page, Page::Create);
        Ok(())
    }

    #[test]
    fn first_run_is_idempotent_and_respects_update_opt_out() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        app.s.updates.automatic = false;
        app.start_services();
        app.start_services();
        assert!(!app.checking_updates);
        let count = app.s.jobs.len();
        assert!(!app.installing(true));
        assert_eq!(
            count,
            usize::from(!bop_not_slop::generation::engines().is_empty())
        );
        drop(app);
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        app.start_services();
        assert!(!app.checking_updates);
        assert_eq!(app.s.jobs.len(), count);
        assert!(app.s.jobs.iter().all(|j| j.status == Status::Interrupted));
        Ok(())
    }
    #[test]
    #[ignore = "Public 9.5 MB LoRA through the real studio queue and Library"]
    fn live_catalog_to_create() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().to_owned();
        let mut app = Studio::new(&Context::default(), root.clone(), Instant::now())?;
        spin(&mut app, |a| a.cache_ready)?;
        let items = catalog::search("Civitai", "", "All", Kind::Lora, None)?;
        let id = "d9cf2f88dec53a8dd8c09aba2b1d67963b265ebdf8255660f5bcd7f1c8edba33";
        let model = items
            .iter()
            .find(|m| m.id() == id)
            .context("Public test model unavailable")?
            .clone();
        anyhow::ensure!(model.installable() && model.bytes < 12_000_000);
        app.merge(items);
        app.add_model(&model);
        spin(&mut app, |a| {
            a.active.is_none() && a.s.jobs.iter().all(|j| j.status != Status::Waiting)
        })?;
        anyhow::ensure!(
            app.s.jobs[0].status == Status::Done,
            "{}",
            app.s.jobs[0].note
        );
        app.s.page = Page::Library;
        app.save_state();
        drop(app);
        let mut reopened = Studio::new(&Context::default(), root, Instant::now())?;
        spin(&mut reopened, |a| a.cache_ready)?;
        let installed = reopened
            .models
            .iter()
            .find(|m| m.id() == id)
            .context("Missing installed file")?
            .clone();
        let path = installed.path.clone().context("No local path")?;
        assert!(path.is_file());
        reopened.use_model(&installed);
        reopened.use_model(&installed);
        assert_eq!(reopened.s.page, Page::Create);
        assert_eq!(reopened.s.gen_settings.loras.len(), 1);
        assert_eq!(reopened.s.gen_settings.loras[0].path, path);
        Ok(())
    }

    #[test]
    fn migration_preserves_custom_worker_paths() -> Result<()> {
        let old = br#"{"workers":{"renderer":"custom/sd-cli","trainer":"local/trainer"}}"#;
        let s: State = serde_json::from_slice(old)?;
        assert!(s.updates.automatic);
        assert!(bop_not_slop::bootstrap::plan(&s.workers).is_empty());
        Ok(())
    }
    #[test]
    fn restart_retains_settings_and_keeps_credentials_out_of_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let context = Context::default();
        let root = dir.path().to_path_buf();
        let mut app = Studio::new(&context, root.clone(), Instant::now())?;
        spin(&mut app, |a| a.cache_ready)?;
        app.tokens[0] = "test-token-do-not-write".into();
        app.s.gen_settings.prompt = "a tower in the snow".into();
        app.s.training.folder = dir.path().join("No numeric prefix");
        app.s.view.reduced = true;
        app.enqueue(Task::Generate(Box::new(app.s.gen_settings.clone()), None));
        assert!(Studio::new(&context, root.clone(), Instant::now()).is_err());
        drop(app);
        assert!(!fs::read_to_string(root.join("studio.json"))?.contains("test-token"));
        let app = Studio::new(&Context::default(), root, Instant::now())?;
        assert_eq!(app.s.jobs[0].status, Status::Interrupted);
        assert_eq!(app.s.gen_settings.prompt, "a tower in the snow");
        assert_eq!(app.s.training.folder, dir.path().join("No numeric prefix"));
        assert!(app.s.view.reduced);
        Ok(())
    }
    #[test]
    fn failed_batch_stops_before_starting_another_copy() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), tmp.path().into(), Instant::now())?;
        app.s.workers.renderer = tmp.path().join("missing-engine");
        app.s.gen_settings.model = tmp.path().join("missing.safetensors");
        app.s.gen_settings.prompt = "trees".into();
        app.batch_count = 3;
        app.submit();
        assert_eq!(app.s.jobs.len(), 3);
        spin(&mut app, |a| a.s.jobs[0].status == Status::Failed)?;
        assert!(
            app.s.jobs[1..]
                .iter()
                .all(|job| job.status == Status::Cancelled)
        );
        assert!(app.active.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "Needs BOP_SD_CLI and BOP_SDXS. Observe a real intermediate draft and interrupt."]
    fn observe_step_and_interrupt_batch() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), tmp.path().into(), Instant::now())?;
        app.s.workers.renderer = std::env::var("BOP_SD_CLI")?.into();
        let g = &mut app.s.gen_settings;
        g.model = std::env::var("BOP_SDXS")?.into();
        g.sdxs_defaults();
        g.steps = 6;
        g.threads = 2;
        g.width = 256;
        g.height = 256;
        g.prompt = "a red teapot".into();
        app.batch_count = 2;
        app.submit();
        anyhow::ensure!(app.s.jobs.len() == 2, "{}", app.note);
        spin(&mut app, |a| {
            a.step_texture.is_some() || matches!(a.s.jobs[0].status, Status::Done | Status::Failed)
        })?;
        let active = app.active.as_ref().context("No intermediate preview")?;
        assert!(active.progress.0 < 6);
        assert_eq!(app.step_texture.as_ref().unwrap().size(), [32, 32]);
        active.cancel.store(true, Ordering::Relaxed);
        spin(&mut app, |a| a.active.is_none())?;
        assert!(app.step_texture.is_none());
        assert!(
            app.s
                .jobs
                .iter()
                .all(|j| j.status == Status::Cancelled && j.output.is_none())
        );
        assert_eq!(fs::read_dir(tmp.path().join("runs"))?.count(), 0);
        Ok(())
    }

    #[test]
    #[ignore = "Requires BOP_SD_CLI and BOP_SDXS. Real local integration, no downloads."]
    fn studio_queues_renders_and_reopens_a_real_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().to_path_buf();
        let mut app = Studio::new(&Context::default(), root.clone(), Instant::now())?;
        spin(&mut app, |a| a.cache_ready)?;
        let model = PathBuf::from(std::env::var("BOP_SDXS")?);
        app.selected(Pick::File, model);
        spin(&mut app, |a| !a.models.is_empty() || a.failed)?;
        anyhow::ensure!(!app.models.is_empty(), "{}", app.note);
        app.use_model(&app.models[0].clone());
        app.s.workers.renderer = std::env::var("BOP_SD_CLI")?.into();
        let g = &mut app.s.gen_settings;
        g.sdxs_defaults();
        g.width = 256;
        g.height = 256;
        g.threads = 2;
        g.prompt = "sunlit mountains reflected on a still lake".into();
        app.enqueue(Task::Generate(Box::new(app.s.gen_settings.clone()), None));
        spin(&mut app, |a| {
            matches!(a.s.jobs[0].status, Status::Done | Status::Failed)
        })?;
        let j = app.s.jobs[0].clone();
        anyhow::ensure!(j.status == Status::Done, "{}", j.note);
        eprintln!("Real SDXS end-to-end queued render took {} ms", j.millis);
        let mut a = app.s.gen_settings.clone();
        a.prompt = a.prompt.replace("mountains", "hills");
        let mut b = a.clone();
        b.prompt = b.prompt.replace("hills", "trees");
        anyhow::ensure!(app.queue_set(vec![a, b], Some(j.id), &[]), "{}", app.note);
        spin(&mut app, |a| {
            a.s.jobs
                .iter()
                .all(|j| !matches!(j.status, Status::Running | Status::Waiting))
        })?;
        for v in &app.s.jobs[1..] {
            anyhow::ensure!(v.status == Status::Done, "{}", v.note);
            assert_eq!(v.variation_group, Some(app.s.jobs[1].id));
            assert_eq!(
                image::image_dimensions(v.output.as_ref().unwrap())?,
                (256, 256)
            );
        }
        let last = app.s.jobs[2].id;
        assert_ne!(app.s.jobs[1].output, app.s.jobs[2].output);
        assert_eq!(
            app.s.gen_settings.prompt,
            "sunlit mountains reflected on a still lake"
        );
        drop(app);
        let mut app = Studio::new(&Context::default(), root, Instant::now())?;
        spin(&mut app, |a| a.cache_ready)?;
        assert_eq!(app.models.len(), 1);
        assert_eq!(app.s.viewing, Some(last));
        assert_eq!(app.s.jobs[2].variation_group, Some(app.s.jobs[1].id));
        let image = image::open(app.s.jobs[0].output.as_ref().unwrap())?.into_rgb8();
        assert_eq!(image.dimensions(), (256, 256));
        assert!(image.pixels().any(|p| p != image.get_pixel(0, 0)));
        Ok(())
    }
}
