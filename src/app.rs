use crate::{sky::*, ui::*};
use anyhow::{Context as _, Result};
use bop_not_slop::{
    catalog::{self, Kind, Model},
    generation::{Generation, Lora},
    recipe::Recipe,
    runtime::*,
    training::{self, Dataset, Training},
};
use eframe::egui::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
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
    pub page: Page,
    pub view: View,
    pub workers: Workers,
    pub setup_attempted: bool,
    pub updates: bop_not_slop::updates::Preferences,
    pub jobs: Vec<Job>,
    pub gen_settings: Generation,
    pub training: Training,
    pub favorites: HashSet<String>,
    pub selected: String,
    pub viewing: Option<u64>,
    pub compare: Option<u64>,
    pub parent: Option<u64>,
    pub detector: Option<PathBuf>,
    pub snapshot: Option<Generation>,
}

pub enum Pick {
    File,
    Folder,
    Dataset,
    Renderer,
    Trainer,
    Resume,
    Init,
    Mask,
    Vae,
    ClipL,
    ClipG,
    T5,
    Llm,
    Detector,
    Export(PathBuf),
    Kohya(Training),
    SaveRecipe(Vec<u8>),
    LoadRecipe,
}

pub enum Msg {
    UpdateChecked(Result<String>),
    Recipe(Box<Recipe>),
    Loaded(Vec<Model>),
    Scanned(Vec<Model>),
    Hits(usize, String, Result<Vec<Model>>),
    Selected(Pick, PathBuf),
    Inspected(PathBuf, Dataset),
    Texture(String, Result<ColorImage>),
    Detected(PathBuf, Vec<[f32; 4]>),
    Hardware(String, u32),
    Note(String),
    Error(String),
}

pub struct Studio {
    pub root: PathBuf,
    _lock: fs::File,
    pub s: State,
    pub sky: Sky,
    pub models: Vec<Model>,
    pub query: String,
    pub family: String,
    pub kind: Kind,
    pub saved: bool,
    pub sources: [bool; 2],
    pub tokens: [String; 2],
    pub pending: usize,
    pub serial: usize,
    pub note: String,
    pub failed: bool,
    pub hardware: String,
    pub vram: u32,
    pub data: Option<Dataset>,
    pub boxes: Vec<[f32; 4]>,
    pub start_box: Option<Pos2>,
    pub active: Option<Active>,
    pub ctx: Context,
    rx: mpsc::Receiver<Msg>,
    tx: mpsc::Sender<Msg>,
    thumbs: HashMap<String, Option<TextureHandle>>,
    dirty: Option<Instant>,
    cache_ready: bool,
    pub left: bool,
    pub right: bool,
    pub pic: usize,
    pub show_source: bool,
    pub elapsed: f32,
    start: Instant,
    pub preview: bool,
    pub history: usize,
    pub checking_updates: bool,
    dismiss_update: bool,
}

fn read<T: serde::de::DeserializeOwned + Default>(p: &Path) -> Result<T> {
    match fs::read(p) {
        Ok(buf) => {
            Ok(serde_json::from_slice(&buf)
                .with_context(|| format!("Cannot read {}", p.display()))?)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(e.into()),
    }
}

pub fn decode(path: Option<PathBuf>, remote: Option<Model>, bound: u32) -> Result<ColorImage> {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(12000);
    limits.max_image_height = Some(12000);
    limits.max_alloc = Some(384 * 1024 * 1024);
    let img = if let Some(path) = path {
        let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
        reader.limits(limits);
        reader.decode()?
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
    pub fn new(ctx: &Context, root: PathBuf, start: Instant) -> Result<Self> {
        fs::create_dir_all(&root)?;
        let lock = fs::OpenOptions::new()
            .read(true)
            .create(true)
            .truncate(false)
            .write(true)
            .open(root.join("studio.lock"))?;
        fs2::FileExt::try_lock_exclusive(&lock).context("This workspace is already open")?;
        setup(ctx);
        let mut state: State = read(&root.join("studio.json"))?;
        recover(&mut state.jobs);
        let (tx, rx) = mpsc::channel();
        let mut app = Self {
            root,
            _lock: lock,
            s: state,
            sky: Sky::new(ctx),
            models: vec![],
            query: String::new(),
            family: "All".into(),
            kind: Kind::Other,
            saved: false,
            sources: [true, false],
            tokens: Default::default(),
            pending: 0,
            serial: 0,
            note: String::new(),
            failed: false,
            hardware: "Checking devices…".into(),
            vram: 0,
            data: None,
            boxes: vec![],
            start_box: None,
            active: None,
            ctx: ctx.clone(),
            rx,
            tx,
            thumbs: HashMap::new(),
            dirty: None,
            cache_ready: false,
            left: true,
            right: true,
            pic: 0,
            show_source: false,
            elapsed: 0.,
            start,
            preview: false,
            history: 0,
            checking_updates: false,
            dismiss_update: false,
        };
        let index = app.root.join("catalog.json");
        app.spawn(move || Ok(Msg::Loaded(read(&index)?)));
        app.spawn(|| {
            let cpus = thread::available_parallelism().map_or(1, |n| n.get());
            let mut desc = format!("{} · {} threads", std::env::consts::ARCH, cpus);
            let mut vram = 0;
            if let Ok(out) = hidden(std::process::Command::new("nvidia-smi").args([
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ]))
            .output()
            {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let f: Vec<_> = line.split(", ").collect();
                    if f.len() == 3 {
                        desc.push_str(&format!("\n{} · {} of {} MiB free", f[0], f[2], f[1]));
                        vram = vram.max(f[2].parse().unwrap_or(0));
                    }
                }
            }
            Ok(Msg::Hardware(desc, vram))
        });
        if app.s.page == Page::Train && !app.s.training.folder.as_os_str().is_empty() {
            app.inspect();
        }
        Ok(app)
    }
    pub fn say(&mut self, msg: impl Into<String>) {
        self.note = msg.into();
        self.failed = false;
    }
    pub fn error(&mut self, e: impl Into<String>) {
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
        let key = format!(
            "{size}-{}",
            path.map_or_else(
                || remote.map_or("", |m| m.id()).to_string(),
                |p| p.display().to_string()
            )
        );
        if let Some(t) = self.thumbs.get(&key) {
            return t.clone();
        }
        if self.thumbs.len() >= 36 {
            self.thumbs.clear();
        }
        self.thumbs.insert(key.clone(), None);
        let path = path.map(Path::to_owned);
        let remote = remote.cloned();
        self.spawn(move || Ok(Msg::Texture(key, decode(path, remote, size))));
        None
    }
    pub fn save_state(&mut self) {
        self.dirty = None;
        let result = serde_json::to_vec(&self.s)
            .map_err(anyhow::Error::from)
            .and_then(|b| atomic_bytes(&self.root.join("studio.json"), &b));
        if let Err(e) = result {
            self.error(format!("Could not save workspace. {e}"));
        }
    }
    fn merge(&mut self, items: Vec<Model>) {
        catalog::merge(&mut self.models, items);
        if self.cache_ready {
            let result = serde_json::to_vec(&self.models)
                .map_err(anyhow::Error::from)
                .and_then(|b| atomic_bytes(&self.root.join("catalog.json"), &b));
            if let Err(e) = result {
                self.error(format!("Index save failed. {e}"));
            }
        }
    }
    pub fn inspect(&mut self) {
        let path = self.s.training.folder.clone();
        self.data = None;
        self.pic = 0;
        self.say("Reviewing training images…");
        self.spawn(move || {
            let set = training::inspect(&path)?;
            Ok(Msg::Inspected(path, set))
        });
    }
    pub fn pick(&self, what: Pick) {
        self.spawn(move || {
            let d = rfd::FileDialog::new();
            let chosen = match &what {
                Pick::Folder | Pick::Dataset => d.pick_folder(),
                Pick::Init | Pick::Mask => d
                    .add_filter("Image", &["png", "jpg", "jpeg", "webp"])
                    .pick_file(),
                Pick::Renderer | Pick::Trainer => d
                    .set_title("Choose a trusted local engine executable")
                    .pick_file(),
                Pick::Export(_) => d
                    .set_file_name("Bop Not Slop.png")
                    .add_filter("PNG", &["png"])
                    .save_file(),
                Pick::LoadRecipe => d.add_filter("Recipe", &["json"]).pick_file(),
                Pick::SaveRecipe(_) => d
                    .set_file_name("recipe.json")
                    .add_filter("Recipe", &["json"])
                    .save_file(),
                Pick::Kohya(_) => d
                    .set_file_name("dataset.toml")
                    .add_filter("Dataset", &["toml"])
                    .save_file(),
                _ => d.add_filter("Model", &["safetensors", "gguf"]).pick_file(),
            };
            if let Some(p) = chosen {
                match &what {
                    Pick::Export(src) => {
                        let b = fs::read(src)?;
                        atomic_bytes(&p, &b)?;
                        return Ok(Msg::Note(format!("Exported {}", p.display())));
                    }
                    Pick::SaveRecipe(body) => {
                        atomic_bytes(&p, body)?;
                        return Ok(Msg::Note(format!("Saved {}", p.display())));
                    }
                    Pick::LoadRecipe => return Ok(Msg::Recipe(Box::new(Recipe::read(&p)?))),
                    Pick::Kohya(t) => {
                        training::export_kohya(t, &p)?;
                        return Ok(Msg::Note(format!("Saved {}", p.display())));
                    }
                    _ => return Ok(Msg::Selected(what, p)),
                }
            }
            Ok(Msg::Note(String::new()))
        });
    }
    pub fn selected(&mut self, what: Pick, path: PathBuf) {
        let g = &mut self.s.gen_settings;
        match what {
            Pick::File | Pick::Folder => {
                self.say("Indexing models in place…");
                self.spawn(move || Ok(Msg::Scanned(catalog::scan(&path)?)));
            }
            Pick::Renderer => self.s.workers.renderer = path,
            Pick::Trainer => self.s.workers.trainer = path,
            Pick::Dataset => {
                self.s.training.folder = path;
                self.inspect();
            }
            Pick::Resume => self.s.training.resume = Some(path),
            Pick::Init => {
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
            _ => (),
        }
        self.dirty = Some(Instant::now());
    }
    pub fn use_model(&mut self, m: &Model) {
        let Some(path) = &m.path else { return };
        let g = &mut self.s.gen_settings;
        if m.kind == Kind::Lora {
            if !g.loras.iter().any(|l| l.path == *path) {
                g.loras.push(Lora {
                    path: path.clone(),
                    weight: 0.8,
                });
            }
        } else {
            g.model = path.clone();
            if m.family == "SDXS" {
                g.sdxs_defaults();
            }
        }
        self.s.page = Page::Create;
        self.say(format!("Added {} to Create", m.name));
    }
    pub fn enqueue(&mut self, task: Task) {
        let job = Job::new(task, &self.s.jobs);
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
    fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::UpdateChecked(result) => {
                self.checking_updates = false;
                self.s.updates.record(stamp(), result);
                self.ctx.request_repaint();
                self.save_state();
            }
            Msg::Recipe(r) => match r.resolve(&self.models) {
                Ok((mut g, note)) => {
                    let old = &self.s.gen_settings;
                    g.threads = old.threads;
                    g.vram_gb = old.vram_gb;
                    g.backend = old.backend.clone();
                    g.low_memory = old.low_memory;
                    self.s.snapshot = Some(std::mem::replace(&mut self.s.gen_settings, g));
                    self.boxes.clear();
                    self.show_source = false;
                    self.s.page = Page::Create;
                    self.s.parent = None;
                    self.say(note);
                }
                Err(e) => self.error(format!("{e:#}")),
            },
            Msg::Note(s) => self.say(s),
            Msg::Error(s) => self.error(s),
            Msg::Hardware(s, v) => {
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
            Msg::Loaded(items) => {
                if self.models.is_empty() {
                    self.models = items;
                    self.cache_ready = true;
                } else {
                    self.cache_ready = true;
                    self.merge(items);
                }
            }
            Msg::Selected(p, path) => self.selected(p, path),
            Msg::Scanned(items) => {
                let n = items.len();
                if let Some(first) = items.first() {
                    self.s.selected = first.id().into();
                }
                self.merge(items);
                self.s.page = Page::Library;
                self.clear_filters();
                self.say(format!("{n} model files indexed. Originals kept in place."));
            }
            Msg::Hits(i, source, result) => {
                if i != self.serial {
                    return;
                }
                self.pending = self.pending.saturating_sub(1);
                match result {
                    Ok(items) => {
                        let n = items.len();
                        if self.s.selected.is_empty()
                            && let Some(first) = items.first()
                        {
                            self.s.selected = first.id().into();
                        }
                        self.merge(items);
                        self.note.push_str(&format!("   {source}  ·  {n} versions"));
                    }
                    Err(e) => {
                        self.failed = true;
                        self.note.push_str(&format!("   {source}  ·  {e:#}"));
                    }
                }
            }
            Msg::Inspected(path, set) => {
                if self.s.training.folder == path {
                    self.say(format!("{} usable images", set.samples.len()));
                    self.data = Some(set);
                }
            }
            Msg::Texture(key, result) => match result {
                Ok(img) => {
                    self.thumbs.insert(
                        key,
                        Some(
                            self.ctx
                                .load_texture("preview", img, TextureOptions::LINEAR),
                        ),
                    );
                }
                Err(e) => self.error(format!("Preview unavailable. {e}")),
            },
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
        if !self.s.setup_attempted {
            self.s.setup_attempted = true;
            let mut plan = bop_not_slop::bootstrap::plan(&self.s.workers);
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
            let result = loop {
                match active.rx.try_recv() {
                    Ok(bop_not_slop::runtime::Event::Progress(x, y)) => active.progress = (x, y),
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
                let job = self.s.jobs.iter_mut().find(|j| j.id == id).unwrap();
                job.millis = ms;
                match result {
                    Ok(c) => {
                        job.status = Status::Done;
                        job.output = Some(c.output.clone());
                        let task = job.task.clone();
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
                                } else {
                                    self.s.detector = Some(c.output);
                                }
                            }
                            Task::AutoRenderer => {
                                if self.s.workers.renderer.as_os_str().is_empty() {
                                    self.s.workers.renderer = c.output;
                                }
                                note = "Renderer verified and ready.".into();
                            }
                            Task::AutoTrainer => {
                                if self.s.workers.trainer.as_os_str().is_empty() {
                                    self.s.workers.trainer = c.output;
                                }
                                note = if self.s.workers.renderer.as_os_str().is_empty() {
                                    "Trainer ready. Retry renderer setup in Queue.".into()
                                } else {
                                    "Setup complete. Add your own model or get the SDXS starter."
                                        .into()
                                };
                            }
                            Task::Renderer(_) => self.s.workers.renderer = c.output,
                            Task::Trainer(_) => self.s.workers.trainer = c.output,
                            Task::TrainingBase => {
                                note =
                                    "SD 1.5 training base verified. Choose sd15 in Train.".into();
                            }
                            Task::Train(_) => {
                                note = "Training complete. Open Library to use your LoRA.".into()
                            }
                            Task::Download(_) => {
                                note =
                                    "Verified and installed. Choose Use in Create in the library."
                                        .into()
                            }
                        }
                        self.say(note);
                    }
                    Err(e) => {
                        job.status = if cancelled {
                            Status::Cancelled
                        } else {
                            Status::Failed
                        };
                        job.note = if cancelled {
                            "Cancelled".into()
                        } else {
                            format!("{e:#}")
                        };
                        let note = job.note.clone();
                        self.error(note);
                    }
                }
                self.save_state();
            }
        }
        if self.active.is_none()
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
            self.active = Some(Active::start(
                job,
                self.root.clone(),
                self.s.workers.clone(),
                token,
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
        self.tick();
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
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect::<Vec<_>>()
        });
        for path in drop.into_iter().take(12) {
            let ext = path
                .extension()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            let pick = if self.s.page == Page::Train && ext.is_empty() {
                Pick::Dataset
            } else if matches!(&*ext, "png" | "jpg" | "jpeg" | "webp") {
                self.s.page = Page::Create;
                Pick::Init
            } else {
                Pick::File
            };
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
        let compact = ctx.screen_rect().width() < 1130.;
        TopBottomPanel::top("nav")
            .frame(Frame::new().inner_margin(Margin::symmetric(if compact { 9 } else { 19 }, 12)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = if compact { 4. } else { 8. };
                    let (rect, _) = ui.allocate_exact_size(vec2(39., 39.), Sense::hover());
                    ui.painter().rect(
                        rect,
                        11,
                        col.gamma_multiply(0.09),
                        Stroke::new(1., LINE),
                        StrokeKind::Inside,
                    );
                    let time = if self.active.is_some() && !self.s.view.reduced {
                        ctx.input(|i| i.time) as f32 * 3.
                    } else {
                        1.4
                    };
                    self.sky.orbit(ui.painter(), rect.center(), 15., col, time);
                    if !compact {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.;
                            title(ui, "Bop Not Slop");
                            hint(
                                ui,
                                format!("{} models   ·   Local studio", self.models.len()),
                            );
                        });
                        ui.add_space(24.);
                    }
                    for page in [
                        Page::Discover,
                        Page::Library,
                        Page::Create,
                        Page::Train,
                        Page::History,
                        Page::Queue,
                        Page::Setup,
                    ] {
                        if pill(ui, &format!("{page:?}"), self.s.page == page, col).clicked() {
                            if page == Page::Train
                                && self.data.is_none()
                                && !self.s.training.folder.as_os_str().is_empty()
                            {
                                self.inspect();
                            }
                            if self.s.page != page && matches!(page, Page::Discover | Page::Library)
                            {
                                self.clear_filters();
                            }
                            self.s.page = page;
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Some(a) = &self.active {
                            let (n, d) = a.progress;
                            let label = if d == 0 {
                                "Working…".into()
                            } else {
                                format!("{:.0}%", n as f64 * 100. / d as f64)
                            };
                            if pill(ui, &label, true, col).clicked() {
                                self.s.page = Page::Queue;
                            }
                        } else if pill(ui, "+  Import", false, col)
                            .on_hover_text("Add a checkpoint or LoRA")
                            .clicked()
                        {
                            self.pick(Pick::File);
                        }
                    });
                });
            });
        if !self.dismiss_update
            && let Some(tag) = self.s.updates.available()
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
                        ui.hyperlink_to("Download from GitHub  ↗", bop_not_slop::updates::PAGE);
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
                Task::AutoRenderer => Some("Getting the renderer for this computer…"),
                Task::AutoTrainer => Some("Getting the LoRA trainer…"),
                _ => None,
            });
        if preparing.is_some() || !self.note.is_empty() || self.pending != 0 {
            TopBottomPanel::bottom("notice")
                .frame(
                    Frame::new()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(18, 7)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if preparing.is_some() && ui.button("View queue").clicked() {
                            self.s.page = Page::Queue;
                        }
                        if !self.note.is_empty() && ui.small_button("×").clicked() {
                            self.note.clear();
                        }
                        if self.pending > 0 {
                            ui.spinner();
                        }
                        let text = if self.pending != 0 {
                            "Searching catalogs…"
                        } else if self.failed {
                            &self.note
                        } else {
                            preparing.unwrap_or(&self.note)
                        };
                        ui.add(
                            Label::new(RichText::new(text).color(if self.failed {
                                Color32::LIGHT_RED
                            } else {
                                col
                            }))
                            .truncate(),
                        )
                        .on_hover_text(&self.note);
                    });
                });
        }
        match self.s.page {
            Page::Discover | Page::Library => self.discover(ctx),
            Page::Create => self.create(ctx),
            Page::Train => self.train(ctx),
            Page::Setup => self.settings(ctx),
            Page::History => self.history(ctx),
            Page::Queue => self.queue(ctx),
        }
        if self.elapsed == 0. {
            self.elapsed = self.start.elapsed().as_secs_f32() * 1e3;
        }
    }
}
impl eframe::App for Studio {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        // Draw the first frame before scheduling network and installer work.
        if self.elapsed > 0.0 {
            self.start_services();
        } else {
            ctx.request_repaint();
        }
        self.draw(ctx);
    }
    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        if let Some(a) = &self.active {
            a.cancel.store(true, Ordering::Relaxed);
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(1) {
                if !matches!(
                    a.rx.recv_timeout(Duration::from_millis(130)),
                    Ok(bop_not_slop::runtime::Event::Progress(..))
                ) {
                    break;
                }
            }
        }
        self.save_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn spin(app: &mut Studio, until: impl Fn(&Studio) -> bool) -> Result<()> {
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
        assert!(app.installing(false) && app.installing(true));
        spin(&mut app, |a| !a.installing(false) && !a.installing(true))?;
        for job in &app.s.jobs {
            anyhow::ensure!(job.status == Status::Done, "{}", job.note);
        }
        let workers = app.s.workers.clone();
        assert!(workers.trainer.is_file() && workers.renderer.is_file());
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
    fn first_run_is_idempotent_and_respects_update_opt_out() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        app.s.updates.automatic = false;
        app.start_services();
        app.start_services();
        assert!(!app.checking_updates);
        let count = app.s.jobs.len();
        assert_eq!(count, bop_not_slop::bootstrap::plan(&app.s.workers).len());
        drop(app);
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        app.start_services();
        assert!(!app.checking_updates);
        assert_eq!(app.s.jobs.len(), count);
        assert!(app.s.jobs.iter().all(|j| j.status == Status::Interrupted));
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
        drop(app);
        let mut app = Studio::new(&Context::default(), root, Instant::now())?;
        spin(&mut app, |a| a.cache_ready)?;
        assert_eq!(app.models.len(), 1);
        assert_eq!(app.s.viewing, Some(j.id));
        let image = image::open(app.s.jobs[0].output.as_ref().unwrap())?.into_rgb8();
        assert_eq!(image.dimensions(), (256, 256));
        assert!(image.pixels().any(|p| p != image.get_pixel(0, 0)));
        Ok(())
    }
}
