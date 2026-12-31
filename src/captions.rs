//! Review local suggestions before committing them to a training project.
mod detailed;
mod filter;
use crate::icons::{Icon, external_link};
use crate::{
    app::{Page, Pick, Studio},
    sky::*,
    ui::*,
};
use bop_not_slop::{
    runtime::{Status, Task, atomic_bytes},
    tagger,
    training::{self, Goal, Sample, Training},
    vision,
};
use detailed::Engine;
use eframe::egui::*;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

const MAX_CAPTION: usize = 16_384;

#[derive(Default, PartialEq, Clone, Copy)]
enum Format {
    #[default]
    Tags,
    Sentence,
    Hybrid,
}
impl Format {
    // Only rephrase known labels. Never infer relationships between detections.
    fn render(self, tags: &[&str]) -> String {
        if self == Self::Tags || tags.is_empty() {
            return tags.join(", ");
        }
        let n = if self == Self::Hybrid {
            tags.len().min(3)
        } else {
            tags.len()
        };
        let mut words = tags[..n]
            .iter()
            .map(|tag| match *tag {
                "cat" => "a cat",
                "dog" => "a dog",
                "1girl" => "one girl",
                "1boy" => "one boy",
                "solo" => "a single subject",
                "looking at viewer" => "a gaze toward the viewer",
                "outdoors" => "an outdoor setting",
                "indoors" => "an indoor setting",
                "simple background" => "a simple background",
                "white background" => "a white background",
                other => other,
            })
            .collect::<Vec<_>>();
        let last = words.pop().unwrap();
        let mut sentence = if words.is_empty() {
            format!("The image shows {last}.")
        } else {
            format!("The image shows {} and {last}.", words.join(", "))
        };
        if n < tags.len() {
            sentence.push('\n');
            sentence.push_str(&tags[n..].join(", "));
        }
        sentence
    }
}

#[derive(Default)]
struct Undo {
    edits: Vec<(PathBuf, Option<String>, bool)>,
    captions: bool,
}

type Scores = Vec<(String, f32)>;
enum Update {
    Image(PathBuf, Scores),
    Description(PathBuf, Goal, String, Option<Scores>),
    Failed(PathBuf, String),
    Error(String),
}
struct Batch {
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<Update>,
    done: usize,
    failed: usize,
    total: usize,
}
impl Drop for Batch {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}
#[derive(Default, Eq, PartialEq, Clone, Copy, Debug)]
enum Role {
    Learn,
    #[default]
    Describe,
    Ignore,
}
#[derive(Default)]
pub struct CaptionStudio {
    batch: Option<Batch>,
    filter: filter::Filter,
    engine: Engine,
    details: BTreeMap<PathBuf, (Goal, String)>,
    results: BTreeMap<PathBuf, Scores>,
    selected: BTreeSet<PathBuf>,
    anchor: Option<usize>,
    crop_edit: Option<([f32; 2], bool)>,
    edit: Option<(PathBuf, String)>,
    undo: Vec<Undo>,
    failures: BTreeMap<PathBuf, String>,
    format: Format,
    draft_approved: bool,
    restoring: bool,
    warning: Option<String>,
    search: String,
    replacement: String,
    missing: bool,
    rules: BTreeMap<String, Role>,
    threshold: Option<f32>,
    error: Option<String>,
}
fn default_role(goal: Goal, tag: &str) -> Role {
    if [
        "watermark",
        "signature",
        "artist name",
        "twitter username",
        "web address",
    ]
    .contains(&tag)
    {
        return Role::Ignore;
    }
    let terms: &[&str] = match goal {
        Goal::Character => &[
            " hair",
            " eyes",
            " ears",
            "tail",
            "freckles",
            "mole",
            "horns",
            "hair between eyes",
            "scar",
        ],
        Goal::Style => &[
            "watercolor",
            "sketch",
            "lineart",
            "monochrome",
            "traditional media",
            "pixel art",
            "painting",
            "flat color",
            "greyscale",
            "realistic",
        ],
        Goal::Object => &[
            "metal",
            "leather",
            "wooden",
            "ornament",
            "engraving",
            "pattern",
            "jewelry",
            "embroidery",
        ],
        Goal::Concept => &[
            "holding",
            "hugging",
            "hand on",
            "interacting",
            "transformation",
            "floating",
            "motion blur",
            "magic",
            "glowing",
        ],
    };
    if terms.iter().any(|t| tag.contains(t)) {
        Role::Learn
    } else {
        Role::Describe
    }
}

fn existing<'a>(s: &'a Sample, t: &'a Training) -> &'a str {
    t.description(s).unwrap_or("")
}

fn cached(
    path: &Path,
    root: &Path,
    cancel: &AtomicBool,
) -> anyhow::Result<(PathBuf, Option<Scores>)> {
    use std::io::Read;
    // Key by source and pinned model, independently of format, threshold and goal.
    let mut f = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 128 * 1024];
    loop {
        anyhow::ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let dir = root.join("tags/wd14-4b34d1b-v1");
    let out = dir.join(format!("{:x}.json", hash.finalize()));
    let scores = out
        .symlink_metadata()
        .ok()
        .filter(|m| m.is_file() && m.len() <= 65536)
        .and_then(|_| std::fs::read(&out).ok())
        .and_then(|data| serde_json::from_slice::<Scores>(&data).ok())
        .filter(|scores| {
            scores.len() <= 48
                && scores.iter().all(|(word, p)| {
                    !word.is_empty()
                        && word.len() <= 256
                        && !word.chars().any(char::is_control)
                        && (0.2..=1.).contains(p)
                })
        });
    Ok((out, scores))
}

fn analyze(
    path: PathBuf,
    root: &Path,
    session: &mut Option<tagger::Tagger>,
    cancel: &AtomicBool,
) -> anyhow::Result<Update> {
    // Skip broken images individually, but a failed session startup stops the batch.
    let (out, scores) = match cached(&path, root, cancel) {
        Ok(pair) => pair,
        Err(e) => return Ok(Update::Failed(path, format!("{e:#}"))),
    };
    if let Some(scores) = scores {
        return Ok(Update::Image(path, scores));
    }
    if session.is_none() {
        *session = Some(tagger::Tagger::open(root, cancel)?);
    }
    anyhow::ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let scores = match session.as_mut().unwrap().predict(&path) {
        Ok(scores) => scores,
        Err(e) => return Ok(Update::Failed(path, format!("{e:#}"))),
    };
    // A cache write error must not discard successful predictions.
    if let Some(dir) = out.parent()
        && std::fs::create_dir_all(dir).is_ok()
        && let Ok(bytes) = serde_json::to_vec(&scores)
    {
        let _ = atomic_bytes(&out, &bytes);
    }
    Ok(Update::Image(path, scores))
}
impl CaptionStudio {
    pub fn reset(&mut self) {
        *self = Self {
            engine: self.engine,
            ..Self::default()
        };
    }
    pub fn busy(&self) -> bool {
        self.batch.is_some()
    }
    fn start(&mut self, root: PathBuf, paths: Vec<PathBuf>, ctx: Context, goal: Goal) {
        if paths.is_empty() || self.busy() {
            return;
        }
        let total = paths.len();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let (tx, rx) = mpsc::channel();
        self.batch = Some(Batch {
            cancel,
            rx,
            done: 0,
            failed: 0,
            total,
        });
        self.error = None;
        let engine = self.engine;
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut session = None;
                let mut vision = None;
                if engine != Engine::Fast {
                    bop_not_slop::generation::persistent::release();
                }
                for path in paths {
                    if flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let update = if engine == Engine::Fast {
                        analyze(path, &root, &mut session, &flag)?
                    } else {
                        match detailed::describe(&path, &root, goal, &mut vision, &flag) {
                            Ok(text) if engine == Engine::Hybrid => {
                                match analyze(path, &root, &mut session, &flag)? {
                                    Update::Image(path, tags) => {
                                        Update::Description(path, goal, text, Some(tags))
                                    }
                                    other => other,
                                }
                            }
                            Ok(text) => Update::Description(path, goal, text, None),
                            Err(e) => Update::Failed(path, format!("{e:#}")),
                        }
                    };
                    if flag.load(Ordering::Relaxed) || tx.send(update).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
                anyhow::Ok(())
            }));
            let error = match result {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(format!("{e:#}")),
                Err(_) => {
                    Some("The local captioner stopped unexpectedly. Check compatibility.".into())
                }
            };
            if !flag.load(Ordering::Relaxed)
                && let Some(e) = error
            {
                let _ = tx.send(Update::Error(e));
            }
            drop(tx);
            ctx.request_repaint();
        });
    }
    fn role(&self, goal: Goal, tag: &str) -> Role {
        self.rules
            .get(tag)
            .copied()
            .unwrap_or_else(|| default_role(goal, tag))
    }
    fn cutoff(&self) -> f32 {
        self.threshold.unwrap_or(0.4).max(
            if self.format == Format::Tags || self.engine != Engine::Fast {
                0.2
            } else {
                0.65
            },
        )
    }
    fn suggested(&self, goal: Goal, path: &Path, trigger: &str) -> String {
        let threshold = self.cutoff();
        let mut words = Vec::new();
        for (tag, p) in self.results.get(path).into_iter().flatten() {
            if *p >= threshold
                && self.role(goal, tag) == Role::Describe
                && !tag.eq_ignore_ascii_case(trigger.trim())
                && !words.contains(&tag.as_str())
            {
                words.push(tag.as_str());
                if words.len() == 24 {
                    break;
                }
            }
        }
        if self.engine == Engine::Fast {
            return self.format.render(&words);
        }
        let Some((for_goal, description)) = self.details.get(path) else {
            return String::new();
        };
        if *for_goal != goal {
            return String::new();
        }
        if self.engine == Engine::Hybrid && !self.results.contains_key(path) {
            return String::new();
        }
        if self.engine == Engine::Hybrid && !words.is_empty() {
            format!("{description}\n{}", words.join(", "))
        } else {
            description.clone()
        }
    }
    fn apply(&mut self, t: &mut Training, patch: Vec<(PathBuf, String)>, approved: bool) {
        if patch.iter().any(|(_, value)| value.len() > MAX_CAPTION) {
            self.warning = Some("No changes applied. A caption would exceed 16 KiB.".into());
            return;
        }
        let mut undo = Undo {
            captions: t.captions,
            ..Default::default()
        };
        for (path, value) in patch {
            if t.edits.get(&path) == Some(&value) && (!approved || t.approved.contains(&path)) {
                continue;
            }
            let old = t.edits.insert(path.clone(), value);
            let was_approved = t.approved.remove(&path);
            if approved {
                t.approved.insert(path.clone());
            }
            undo.edits.push((path, old, was_approved));
        }
        if !undo.edits.is_empty() {
            self.warning = None;
            t.captions = true;
            self.remember(undo);
        }
    }
    fn remember(&mut self, undo: Undo) {
        if self.undo.len() >= 20 {
            self.undo.remove(0);
        }
        self.undo.push(undo);
    }
    fn restore(&mut self, t: &mut Training, path: &Path) {
        if let Some(old) = t.edits.remove(path) {
            let approved = t.approved.remove(path);
            self.remember(Undo {
                captions: t.captions,
                edits: vec![(path.to_owned(), Some(old), approved)],
            });
        }
    }
    fn undo(&mut self, t: &mut Training) {
        let Some(undo) = self.undo.pop() else {
            return;
        };
        t.captions = undo.captions;
        for (path, value, approved) in undo.edits.into_iter().rev() {
            if approved {
                t.approved.insert(path.clone());
            } else {
                t.approved.remove(&path);
            }
            match value {
                Some(text) => {
                    t.edits.insert(path, text);
                }
                None => {
                    t.edits.remove(&path);
                }
            }
        }
    }
    fn approve_missing(&mut self, t: &mut Training, samples: &[Sample]) {
        let patch = samples
            .iter()
            .filter(|s| {
                self.visible(s, t)
                    && !t.edits.contains_key(&s.path)
                    && s.caption.is_none()
                    && !t.excluded.contains(&s.path)
                    && (self.selected.is_empty() || self.selected.contains(&s.path))
            })
            .filter_map(|s| {
                let value = self.suggested(t.goal, &s.path, &t.trigger);
                (!value.is_empty()).then(|| (s.path.clone(), value))
            })
            .collect();
        self.apply(t, patch, true);
    }
    fn controls(&mut self, ui: &mut Ui, t: &mut Training, data: &training::Dataset) {
        self.filter_menu(ui);
        if !self.results.is_empty() && self.engine.needs_tags() {
            ui.menu_button("Tag rules", |ui|{
                ui.set_min_width(310.);
                if self.engine==Engine::Fast{ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.format,Format::Tags,"Tags");
                    ui.selectable_value(&mut self.format,Format::Sentence,"Sentence").on_hover_text("A local template using WD14 tags scoring at least 65%. Review wording before approval.");
                    ui.selectable_value(&mut self.format,Format::Hybrid,"Sentence + tags").on_hover_text("A short template sentence followed by more tags. Minimum score 65%.");
                });}
                ui.add(Slider::new(self.threshold.get_or_insert(0.4),0.20..=0.95).text("Threshold"));
                ui.label(format!("{}  ·  Tag roles",t.goal.label())).on_hover_text("Learn leaves a feature for the trigger. Describe includes a tag. Ignore omits metadata or false detections. Omission cannot prevent learning a visible feature. Approved captions stay unchanged.");
                let mut counts=BTreeMap::new();
                let cutoff = self.cutoff();
                for (word,score) in self.results.values().flatten(){
                    if *score>=cutoff { *counts.entry(word).or_insert(0usize)+=1; }
                }
                let mut counts=counts.into_iter().collect::<Vec<_>>();
                counts.sort_by_key(|(_,n)|std::cmp::Reverse(*n));
                let mut changed_rule = None;
                ScrollArea::vertical().max_height(250.).show(ui,|ui|{
                    for (word,n) in counts{
                        let mut role=self.role(t.goal,word);
                        ui.horizontal(|ui|{
                            for r in [Role::Learn,Role::Describe,Role::Ignore] {
                                if ui.selectable_value(&mut role,r,format!("{r:?}")).changed() { changed_rule = Some((word.clone(),r)); }
                            }
                            ui.label(format!("{word}  ·  {n}"));
                        });
                    }
                });
                if let Some((word, role)) = changed_rule { self.rules.insert(word,role); }
                if ui.button("Restore goal defaults").clicked() {self.rules.clear();}
            });
        }
        let can_approve = if self.engine == Engine::Fast {
            !self.results.is_empty()
        } else {
            self.details.values().any(|(goal, _)| *goal == t.goal)
        };
        if can_approve && ui.add_enabled(!self.busy(),Button::new("Accept missing")).on_hover_text("Fill visible missing captions in the selection, or across the visible grid when nothing is selected. Existing captions stay unchanged.").clicked(){
            self.approve_missing(t,&data.samples);
        }
        ui.menu_button(
            if self.selected.is_empty() {
                "Select".to_owned()
            } else {
                format!("{} selected", self.selected.len())
            },
            |ui| {
                if !self.failures.is_empty()
                    && ui
                        .button(format!("Select failed · {}", self.failures.len()))
                        .on_hover_text("Select these images and click Suggest to retry.")
                        .clicked()
                {
                    self.selected = data
                        .samples
                        .iter()
                        .filter(|s| self.visible(s, t) && self.failures.contains_key(&s.path))
                        .map(|s| s.path.clone())
                        .collect();
                    self.anchor = None;
                    ui.close();
                }
                if ui
                    .button(if self.missing || self.filter.active() {
                        "Select visible"
                    } else {
                        "Select all"
                    })
                    .clicked()
                {
                    self.selected = data
                        .samples
                        .iter()
                        .filter(|s| self.visible(s, t))
                        .map(|s| s.path.clone())
                        .collect();
                    ui.close();
                }
                if ui.button("Clear selection").clicked() {
                    self.selected.clear();
                    self.anchor = None;
                    ui.close();
                }
                if !data.duplicates.is_empty() && ui.button("Select duplicate copies").clicked() {
                    self.selected = data
                        .duplicates
                        .iter()
                        .filter_map(|(_, i)| {
                            data.samples
                                .get(*i)
                                .filter(|s| self.visible(s, t))
                                .map(|s| s.path.clone())
                        })
                        .collect();
                    ui.close();
                }
                if (self.filter.active() || self.missing) && !self.selected.is_empty() {
                    self.selected = data
                        .samples
                        .iter()
                        .filter(|s| self.selected.contains(&s.path) && self.visible(s, t))
                        .map(|s| s.path.clone())
                        .collect();
                }
                if !self.selected.is_empty() {
                    for exclude in [true, false] {
                        if ui
                            .button(if exclude {
                                "Exclude from training"
                            } else {
                                "Include in training"
                            })
                            .clicked()
                        {
                            for p in &self.selected {
                                if exclude {
                                    t.excluded.insert(p.clone());
                                } else {
                                    t.excluded.remove(p);
                                }
                            }
                            ui.close();
                        }
                    }
                    ui.add(TextEdit::singleline(&mut self.search).hint_text("Find text"));
                    ui.add(
                        TextEdit::singleline(&mut self.replacement)
                            .char_limit(MAX_CAPTION)
                            .hint_text("Replace with or append"),
                    );
                    let replace = ui
                        .add_enabled(!self.search.is_empty(), Button::new("Replace matches"))
                        .clicked();
                    let append = ui
                        .add_enabled(
                            !self.replacement.trim().is_empty(),
                            Button::new("Append tag"),
                        )
                        .clicked();
                    if replace || append {
                        let mut patch = vec![];
                        for s in &data.samples {
                            if !self.selected.contains(&s.path) {
                                continue;
                            }
                            let old = existing(s, t);
                            let text = if append {
                                join_tag(old, self.replacement.trim(), &t.trigger)
                            } else {
                                let growth =
                                    self.replacement.len().saturating_sub(self.search.len());
                                if growth.saturating_mul(old.matches(&self.search).count())
                                    > MAX_CAPTION.saturating_sub(old.len())
                                {
                                    self.warning = Some(
                                        "No changes applied. A caption would exceed 16 KiB.".into(),
                                    );
                                    ui.close();
                                    return;
                                }
                                old.replace(&self.search, &self.replacement)
                            };
                            if text != old {
                                patch.push((s.path.clone(), text));
                            }
                        }
                        self.apply(t, patch, false);
                        ui.close();
                    }
                }
            },
        );
        if !self.undo.is_empty() && Icon::Undo.button(ui, "Undo caption edits").clicked() {
            self.undo(t);
        }
        if ui
            .toggle_value(&mut self.missing, "Missing")
            .on_hover_text(
                "Only show images without a caption. Changing the filter clears selection.",
            )
            .changed()
        {
            self.selected.clear();
            self.anchor = None;
        }
    }
}

fn join_tag(text: &str, tag: &str, trigger: &str) -> String {
    let mut result = text.to_owned();
    for word in tag.split(',').map(str::trim) {
        if !word.is_empty() && !word.eq_ignore_ascii_case(trigger.trim()) {
            result = append_once(&result, word);
        }
    }
    result
}
fn append_once(text: &str, tag: &str) -> String {
    if text.split(',').any(|s| s.trim().eq_ignore_ascii_case(tag)) {
        text.into()
    } else if text.trim().is_empty() {
        tag.into()
    } else {
        format!("{text}, {tag}")
    }
}

impl Studio {
    pub fn update_captions(&mut self) {
        if let Some(batch) = &mut self.captions.batch {
            loop {
                match batch.rx.try_recv() {
                    Ok(Update::Description(path, goal, text, tags)) => {
                        batch.done += 1;
                        self.captions.failures.remove(&path);
                        if let Some(scores) = tags {
                            self.captions.results.insert(path.clone(), scores);
                        }
                        self.captions.details.insert(path, (goal, text));
                    }
                    Ok(Update::Image(path, scores)) => {
                        batch.done += 1;
                        self.captions.failures.remove(&path);
                        self.captions.results.insert(path, scores);
                    }
                    Ok(Update::Failed(path, reason)) => {
                        batch.done += 1;
                        batch.failed += 1;
                        self.captions.results.remove(&path);
                        self.captions.details.remove(&path);
                        self.captions.failures.insert(path, reason);
                    }
                    Ok(Update::Error(e)) => self.captions.error = Some(e),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        let stopped = batch.cancel.load(Ordering::Relaxed);
                        let failed = batch.failed;
                        let done = batch.done - failed;
                        self.captions.batch = None;
                        if let Some(e) = self.captions.error.take() {
                            self.error(e)
                        } else if stopped {
                            self.say(format!("Canceled. Kept results for {done} images."));
                        } else if failed != 0 {
                            self.say(format!(
                                "{done} analyzed. {failed} failed. Hover warnings for details."
                            ));
                        } else {
                            self.say(format!(
                                "{done} images analyzed. Review suggestions before training."
                            ));
                        }
                        break;
                    }
                }
            }
        }
    }
    pub fn caption_grid(&mut self, ui: &mut Ui) {
        let c = accent(self.s.view.theme);
        if !self.s.projects.is_empty() {
            let mut open = None;
            Icon::Folder.menu(ui, "Other projects", |ui| {
                for (path, t) in &self.s.projects {
                    if ui
                        .button(format!("{}   ·   {}", filename(path), t.goal.label()))
                        .on_hover_text(path.display().to_string())
                        .clicked()
                    {
                        open = Some(path.clone());
                        ui.close();
                    }
                }
            });
            if let Some(path) = open {
                self.selected(Pick::Dataset, path);
                return;
            }
        }
        let Some(data) = self.data.take() else {
            let (r, hit) = ui.allocate_exact_size(ui.available_size(), Sense::click());
            let center = r.center();
            self.sky
                .orbit(ui, center - vec2(0., 48.), 42., c, self.s.view.reduced);
            ui.painter().text(
                center + vec2(0., 13.),
                Align2::CENTER_CENTER,
                "Drop an image folder here",
                strong(18.),
                TEXT,
            );
            ui.painter().text(
                center + vec2(0., 46.),
                Align2::CENTER_CENTER,
                "PNG   ·   JPEG   ·   WebP",
                FontId::proportional(13.),
                MUTED,
            );
            if hit.clicked() {
                self.pick(Pick::Dataset);
            }
            return;
        };
        let samples = &data.samples;
        let mut install = None;
        ui.horizontal_wrapped(|ui|{
            if let Some(b)=&self.captions.batch{
                ui.add(ProgressBar::new(b.done as f32/b.total.max(1) as f32).desired_width(135.).fill(c).text(format!("{} / {}",b.done,b.total)));
                let stopping=b.cancel.load(Ordering::Relaxed);
                if ui.add_enabled(!stopping,Button::new(if stopping {"Stopping…"} else {"Cancel"})).clicked(){b.cancel.store(true,Ordering::Relaxed);}
            } else {
                let tags=tagger::installed(&self.root);
                let detailed=vision::installed(&self.root);
                let goal=self.s.training.goal;
                install=self.captions.engines(ui,tags,detailed,goal);
                let engine=self.captions.engine;
                let ready=(!engine.needs_tags()||tags)&&(engine==Engine::Fast||detailed);
                let pending=self.s.jobs.iter().any(|j|matches!(j.task,Task::Tagger|Task::Vision)&&matches!(j.status,Status::Running|Status::Waiting));
                if pending&&!ready {
                    install=None;
                    if ui.button("Installing…").clicked(){self.s.page=Page::Queue;}
                } else if !ready {
                    if ui.button("Auto caption").on_hover_text("Open Setup to install optional local models.").clicked(){self.s.page=Page::Setup;}
                } else {
                    let enabled=self.active.is_none() && !samples.is_empty();
                    if ui.add_enabled(enabled,Icon::Wand.widget("Suggest")).on_hover_text("Analyze selected or all visible included images locally. Existing text stays intact.").on_disabled_hover_text("Wait for the active job to finish and choose a dataset.").clicked(){
                        let paths: Vec<_>=samples.iter().filter(|s|!self.s.training.excluded.contains(&s.path)&&self.captions.visible(s,&self.s.training)&&(self.captions.selected.is_empty()||self.captions.selected.contains(&s.path))).map(|s|s.path.clone()).collect();
                        if paths.is_empty() {
                            self.captions.warning=Some("Select a visible included image, or clear selection.".into());
                        } else {
                            self.captions.warning=None;
                            self.captions.start(self.root.clone(),paths,self.ctx.clone(),goal);
                        }
                    }
                }
            }
            self.captions.controls(ui,&mut self.s.training,&data);
        });
        if let Some(warning) = &self.captions.warning {
            let mut dismiss = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(warning);
                dismiss = Icon::Close.button(ui, "Dismiss warning").clicked();
            });
            if dismiss {
                self.captions.warning = None;
            }
        }
        if let Some(task) = install {
            self.enqueue(task);
        }
        ui.add_space(6.);
        let visible: Vec<_> = samples
            .iter()
            .enumerate()
            .filter(|(_, s)| self.captions.visible(s, &self.s.training))
            .collect();
        if visible.is_empty() {
            hint(
                ui,
                if samples.is_empty() {
                    "No supported images in this folder."
                } else {
                    "No images match. Clear filters to see all."
                },
            );
        }
        let cols = ((ui.available_width() - 12.) / 148.).floor().clamp(2., 7.) as usize;
        let edge = (((ui.available_width() - 14.) / cols as f32) - ui.spacing().item_spacing.x)
            .clamp(72., 215.)
            .floor();
        let height = edge * 0.81;
        ScrollArea::vertical().id_salt("caption-scroll").show_rows(
            ui,
            height,
            visible.len().div_ceil(cols),
            |ui, rows| {
                for row in rows {
                    ui.horizontal(|ui| {
                        for &(i, sample) in visible.iter().skip(row * cols).take(cols) {
                            let path = &sample.path;
                            let (r, hit) =
                                ui.allocate_exact_size(vec2(edge, height), Sense::click());
                            let tex = self.texture(Some(path), None, 320);
                            let picked = self.captions.selected.contains(path);
                            let excluded = self.s.training.excluded.contains(path);
                            let hover = hit.hovered() || hit.has_focus();
                            let text = existing(sample, &self.s.training);
                            let suggestion = self.captions.suggested(
                                self.s.training.goal,
                                path,
                                &self.s.training.trigger,
                            );
                            let color = if picked || hover { c } else { LINE };
                            let paint = ui.painter();
                            paint.rect_filled(r, 10, PANEL);
                            if let Some(tex) = tex {
                                let size = tex.size_vec2();
                                let dest = Rect::from_center_size(
                                    r.center(),
                                    size * (edge / size.x).min(height / size.y),
                                );
                                Image::new(&tex).corner_radius(8).paint_at(ui, dest);
                                if self.s.training.focal.contains_key(path) || hover {
                                    let [x, y, w, h] = self.s.training.frame(
                                        size.x as u32,
                                        size.y as u32,
                                        self.s
                                            .training
                                            .focal
                                            .get(path)
                                            .copied()
                                            .unwrap_or([0.5; 2]),
                                    );
                                    let scale = dest.width() / size.x;
                                    let cr = Rect::from_min_size(
                                        dest.min + vec2(x as f32, y as f32) * scale,
                                        vec2(w as f32, h as f32) * scale,
                                    );
                                    paint.rect_stroke(
                                        cr,
                                        1,
                                        Stroke::new(1., Color32::WHITE),
                                        StrokeKind::Inside,
                                    );
                                }
                            }
                            if excluded {
                                paint.rect_filled(r, 10, Color32::from_black_alpha(165));
                            }
                            paint.rect_stroke(
                                r,
                                10,
                                Stroke::new(if picked { 2. } else { 1. }, color),
                                StrokeKind::Inside,
                            );
                            let failed = self.captions.failures.get(path);
                            let (glyph, ink, status) = if failed.is_some() {
                                (
                                    Icon::Warning,
                                    Color32::from_rgb(255, 178, 99),
                                    "Analysis failed",
                                )
                            } else if excluded {
                                (Icon::Exclude, MUTED, "Excluded")
                            } else if self.s.training.approved.contains(path) {
                                (Icon::Approved, Color32::from_rgb(95, 229, 183), "Approved")
                            } else if self.s.training.edits.contains_key(path) {
                                (
                                    Icon::Edit,
                                    TEXT,
                                    if text.is_empty() {
                                        "Trigger only"
                                    } else {
                                        "Edited"
                                    },
                                )
                            } else if !text.is_empty() {
                                (Icon::Document, TEXT, "Original")
                            } else if !suggestion.is_empty() {
                                (Icon::Spark, c, "Suggested")
                            } else {
                                (
                                    Icon::Pencil,
                                    MUTED,
                                    if self.captions.engine != Engine::Fast
                                        && self.captions.details.contains_key(path)
                                    {
                                        "Run Suggest for this goal"
                                    } else if self.captions.results.contains_key(path) {
                                        "No matching tags"
                                    } else {
                                        "Missing"
                                    },
                                )
                            };
                            let mark = r.right_bottom() - vec2(17., 17.);
                            paint.circle_filled(mark, 12., PANEL);
                            glyph.paint(paint, mark, 16., ink);
                            if picked || hover {
                                let pos = r.left_top() + vec2(17., 17.);
                                paint.circle_filled(pos, 10., if picked { c } else { PANEL });
                                if picked {
                                    Icon::Check.paint(paint, pos, 14., PANEL);
                                }
                            }
                            if hit.clicked() {
                                let mods = ui.input(|i| i.modifiers);
                                if mods.shift {
                                    let first = self.captions.anchor.unwrap_or(i);
                                    for &(j, m) in &visible {
                                        if j >= i.min(first) && j <= i.max(first) {
                                            self.captions.selected.insert(m.path.clone());
                                        }
                                    }
                                } else if mods.command
                                    || hit.interact_pointer_pos().is_some_and(|p| {
                                        p.x - r.left() < 35. && p.y - r.top() < 35.
                                    })
                                {
                                    if !self.captions.selected.remove(path) {
                                        self.captions.selected.insert(path.clone());
                                    }
                                } else {
                                    self.captions.draft_approved = false;
                                    self.captions.restoring = false;
                                    self.captions.edit = Some((path.clone(), text.into()));
                                }
                                self.captions.anchor = Some(i);
                            }
                            hit.on_hover_ui(|ui| {
                                ui.set_max_width(290.);
                                ui.label(format!("{status}  ·  {}", filename(path)));
                                if let Some(reason) = failed {
                                    ui.label(reason);
                                }
                                if !text.is_empty() {
                                    ui.add(Label::new(text).truncate());
                                }
                                if !suggestion.is_empty() {
                                    ui.colored_label(c, format!("Suggested · {suggestion}"));
                                }
                                hint(ui, "Click to edit or crop. Shift selects a range.");
                            });
                        }
                    });
                }
            },
        );
        if let Some((path, mut text)) = self.captions.edit.take() {
            let mut close = false;
            let suggestion =
                self.captions
                    .suggested(self.s.training.goal, &path, &self.s.training.trigger);
            let mut focal = self
                .s
                .training
                .focal
                .get(&path)
                .copied()
                .unwrap_or([0.5; 2]);
            let mut included = !self.s.training.excluded.contains(&path);
            if let Some((f, i)) = self.captions.crop_edit {
                focal = f;
                included = i;
            }
            let texture = self.texture(Some(&path), None, 640);
            let modal=Modal::new(Id::new(("caption-editor",&path)))
                .show(ui.ctx(), |ui| {
                    ui.set_width(440.);
                    ui.label(RichText::new(short_filename(&path)).font(strong(15.)))
                        .on_hover_text(path.display().to_string());
                    if let Some(tex) = texture {
                        let dims = tex.size_vec2();
                        let size = dims * (440. / dims.x).min(160. / dims.y);
                        let (panel, r) =
                            ui.allocate_exact_size(vec2(440., size.y), Sense::click_and_drag());
                        let rect = Rect::from_center_size(panel.center(), size);
                        Image::new(&tex).paint_at(ui, rect);
                        if (r.clicked() || r.dragged())
                            && let Some(pt) = r.interact_pointer_pos()
                        {
                            let f = (pt - rect.min) / size;
                            focal = [f.x.clamp(0., 1.), f.y.clamp(0., 1.)];
                        }
                        let [x, y, w, h] =
                            self.s.training.frame(dims.x as u32, dims.y as u32, focal);
                        let scale = rect.width() / dims.x;
                        let crop = Rect::from_min_size(
                            rect.min + vec2(x as f32, y as f32) * scale,
                            vec2(w as f32, h as f32) * scale,
                        );
                        for (from, to) in [
                            (rect.min, crop.left_bottom()),
                            (crop.right_top(), rect.max),
                            (rect.min, crop.right_top()),
                            (crop.left_bottom(), rect.max),
                        ] {
                            let region = Rect::from_min_max(from, to);
                            if region.is_positive() {
                                ui.painter()
                                    .rect_filled(region, 0, Color32::from_black_alpha(90));
                            }
                        }
                        ui.painter()
                            .rect_stroke(crop, 1, Stroke::new(1.6, c), StrokeKind::Inside);
                        r.on_hover_text(
                            "Drag to move the training crop and focus point. Your original stays intact.",
                        );
                    }
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut included, "Use in training");
                        if ui.button("Center crop").clicked() {
                            focal = [0.5; 2];
                        }
                        if ui.button("Original caption").clicked() {
                            self.captions.restoring=true;
                            self.captions.draft_approved=false;
                            text = samples
                                .iter()
                                .find(|s| s.path == path)
                                .and_then(|s| s.caption.clone())
                                .unwrap_or_default();
                        }
                    });
                    ScrollArea::vertical().id_salt("draft").max_height(86.).show(ui,|ui|{
                        if ui.add(TextEdit::multiline(&mut text)
                            .desired_width(f32::INFINITY)
                            .desired_rows(3)
                            .hint_text("Caption without trigger…")).changed() { self.captions.draft_approved=false; }
                    });
                    if !suggestion.is_empty() {
                        ui.horizontal(|ui| {
                            if ui.button("Use suggestion").on_hover_text("Replace the draft. Apply to save, or Cancel to keep the current caption.").clicked() {
                                text = suggestion.clone();
                                self.captions.draft_approved=true;
                            }
                            ui.add(Label::new(RichText::new(&suggestion).color(MUTED)).truncate())
                                .on_hover_text(&suggestion);
                        });
                    }
                    ui.horizontal(|ui|{
                        ui.menu_button("Tags", |ui| {
                            ui.set_width(290.);
                            ScrollArea::vertical().max_height(175.).show(ui,|ui|{
                                let mut remove=None;
                                for (i,word) in text.split(',').enumerate() {
                                    ui.horizontal(|ui|{
                                        if Icon::Close.button(ui,"Remove from draft").clicked() { remove=Some(i); }
                                        ui.add(Label::new(word.trim()).truncate()).on_hover_text(word);
                                    });
                                }
                                if let Some(index)=remove {
                                    text=text.split(',').enumerate().filter_map(|(i,s)| (i!=index).then_some(s.trim())).collect::<Vec<_>>().join(", ");
                                    self.captions.draft_approved=false;
                                }
                                if let Some(scores) = self.captions.results.get(&path) {
                                    ui.separator();
                                    for (word, p) in scores {
                                        let role=self.captions.role(self.s.training.goal,word);
                                        let trigger=&self.s.training.trigger;
                                        let present=word.eq_ignore_ascii_case(trigger.trim()) || text.split(',').any(|s|s.trim().eq_ignore_ascii_case(word));
                                        if ui.add_enabled(!present,Icon::Add.widget(&format!("{word}   ·   {:.0}%   ·   {role:?}", p * 100.))).clicked() {
                                            text = join_tag(&text, word,trigger);
                                            self.captions.draft_approved=false;
                                        }
                                    }
                                }
                            });
                        }).response.on_hover_text("Remove comma-separated tags or add WD14 detections.");
                        if text.len()>MAX_CAPTION {
                            ui.label("Over 16 KiB");
                            if ui.button("Trim to fit").on_hover_text("Shorten this draft to the last complete character within 16 KiB.").clicked(){
                                text.truncate(text.floor_char_boundary(MAX_CAPTION));
                                self.captions.draft_approved=false;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            close = true;
                        }
                        if ui
                            .add_enabled(
                                text.len() <= MAX_CAPTION,
                                Button::new(RichText::new("Apply").color(PANEL)).fill(c),
                            )
                            .clicked()
                        {
                            let t = &mut self.s.training;
                            if focal == [0.5; 2] {
                                t.focal.remove(&path);
                            } else {
                                t.focal.insert(path.clone(), focal);
                            }
                            if included {
                                t.excluded.remove(&path);
                            } else {
                                t.excluded.insert(path.clone());
                            }
                            if let Some(s) = samples.iter().find(|s| s.path == path)
                            {
                                if s.caption.as_deref().unwrap_or_default() == text.trim() && (self.captions.restoring || existing(s,t) != text.trim()) {
                                    self.captions.restore(t,&path);
                                } else if existing(s, t) != text.trim() || self.captions.draft_approved {
                                    self.captions.apply(t, vec![(path.clone(), text.trim().to_owned())],self.captions.draft_approved);
                                }
                            }
                            close = true;
                        }
                    });
                });
            if !close && !modal.should_close() {
                self.captions.crop_edit = Some((focal, included));
                self.captions.edit = Some((path, text));
            } else {
                self.captions.crop_edit = None;
            }
        }
        self.data = Some(data);
    }
}
fn short_filename(path: &Path) -> String {
    filename(path).chars().take(46).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn goals_keep_subject_or_style_out_of_proposed_captions() {
        let mut studio = CaptionStudio::default();
        let p = PathBuf::from("sample.png");
        studio.results.insert(
            p.clone(),
            vec![
                ("white hair".into(), 0.9),
                ("watercolor".into(), 0.89),
                ("rain".into(), 0.8),
                ("signature".into(), 0.7),
            ],
        );
        assert_eq!(
            studio.suggested(Goal::Character, &p, ""),
            "watercolor, rain"
        );
        assert_eq!(studio.suggested(Goal::Style, &p, ""), "white hair, rain");
        studio.rules.insert("white hair".into(), Role::Describe);
        assert_eq!(
            studio.suggested(Goal::Character, &p, ""),
            "white hair, watercolor, rain"
        );
    }
    #[test]
    fn roles_and_formatting_respect_confidence_and_trigger() {
        let mut cs = CaptionStudio::default();
        let path = PathBuf::from("photo.webp");
        cs.results.insert(
            path.clone(),
            vec![
                ("magic".into(), 0.95),
                ("metal".into(), 0.93),
                ("rain".into(), 0.9),
                ("indoors".into(), 0.7),
                ("cat".into(), 0.69),
                ("dog".into(), 0.67),
                ("sky".into(), 0.44),
                ("signature".into(), 0.99),
            ],
        );
        assert_eq!(
            cs.suggested(Goal::Object, &path, "Rain"),
            "magic, indoors, cat, dog, sky"
        );
        assert_eq!(
            cs.suggested(Goal::Concept, &path, "Rain"),
            "metal, indoors, cat, dog, sky"
        );
        cs.rules.insert("cat".into(), Role::Ignore);
        cs.rules.insert("metal".into(), Role::Learn);
        cs.format = Format::Sentence;
        assert_eq!(
            cs.suggested(Goal::Concept, &path, "Rain"),
            "The image shows an indoor setting and a dog."
        );
        cs.format = Format::Hybrid;
        cs.rules.clear();
        assert_eq!(
            cs.suggested(Goal::Concept, &path, "Rain"),
            "The image shows metal, an indoor setting and a cat.\ndog"
        );
        cs.threshold = Some(0.95);
        assert!(cs.suggested(Goal::Concept, &path, "Rain").is_empty());
        assert_eq!(
            join_tag("snow", "Snow, rain, rain, MAGIC", "magic"),
            "snow, rain"
        );
    }
    #[test]
    fn bulk_overflow_is_atomic_and_undo_restores_approval() {
        let mut cs = CaptionStudio::default();
        let mut t = Training::default();
        let path = PathBuf::from("a.png");
        cs.apply(
            &mut t,
            vec![
                (path.clone(), "ok".into()),
                ("b.png".into(), "💚".repeat(4097)),
            ],
            true,
        );
        assert!(cs.warning.is_some() && t.edits.is_empty() && !t.captions);
        cs.apply(&mut t, vec![(path.clone(), "rain".into())], true);
        cs.apply(&mut t, vec![(path.clone(), "wind".into())], false);
        assert!(!t.approved.contains(&path));
        cs.undo(&mut t);
        assert!(t.approved.contains(&path));
        cs.restore(&mut t, &path);
        assert!(!t.approved.contains(&path) && t.edits.is_empty());
        cs.undo(&mut t);
        assert!(t.approved.contains(&path));
        assert_eq!(t.edits[&path], "rain");
        cs.undo(&mut t);
        assert!(t.approved.is_empty() && t.edits.is_empty() && !t.captions);
    }
    #[test]
    fn bad_file_and_cancel_do_not_require_an_onnx_session() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let path = root.join("test.jpg");
        let cancel = AtomicBool::new(false);
        let mut session = None;
        assert!(matches!(
            analyze(path.clone(), root, &mut session, &cancel)?,
            Update::Failed(..)
        ));
        std::fs::write(&path, b"example")?;
        let (cache, _) = cached(&path, root, &cancel)?;
        std::fs::create_dir_all(cache.parent().unwrap())?;
        std::fs::write(cache, br#"[["rain",0.9]]"#)?;
        assert!(
            matches!(analyze(path.clone(),root,&mut session,&cancel)?,Update::Image(_,tags) if tags.len()==1)
        );
        cancel.store(true, Ordering::Relaxed);
        assert!(cached(&path, root, &cancel).is_err());
        assert!(session.is_none());
        Ok(())
    }
    #[test]
    fn bulk_approval_preserves_originals_manual_edits_and_selection() {
        let mut cs = CaptionStudio::default();
        let mut t = Training::default();
        let mut samples = vec![];
        for i in 0..5 {
            let path = PathBuf::from(format!("{i}.jpg"));
            cs.results.insert(path.clone(), vec![("book".into(), 0.9)]);
            if i != 4 {
                cs.selected.insert(path.clone());
            }
            samples.push(Sample {
                path,
                caption: (i == 0).then(|| "original".into()),
                width: 1,
                height: 1,
            });
        }
        t.edits.insert(samples[1].path.clone(), "manual".into());
        t.excluded.insert(samples[2].path.clone());
        cs.approve_missing(&mut t, &samples);
        assert!(t.captions);
        assert_eq!(t.edits.len(), 2);
        assert_eq!(t.edits[&samples[3].path], "book");
        cs.undo(&mut t);
        assert_eq!(t.edits.len(), 1);
        assert_eq!(existing(&samples[0], &t), "original");
    }
}
