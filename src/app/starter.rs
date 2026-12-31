//! One optional question, then one approval for the exact files shown.
//! Only goal tags and model names leave this device. Never search for prompts.
use super::*;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Goal {
    Anime,
    Photo,
    Illustration,
}
impl Goal {
    fn tag(self) -> &'static str {
        match self {
            Self::Anime => "anime",
            Self::Photo => "realistic",
            Self::Illustration => "illustration",
        }
    }
    fn fallback(self, xl: bool) -> (&'static str, u64) {
        match (self, xl) {
            (Self::Anime, false) => ("MeinaMix", 948574),
            (Self::Anime, true) => ("Animagine XL", 403131),
            (Self::Photo, false) => ("Realistic Vision", 130072),
            (Self::Photo, true) => ("RealVisXL", 789646),
            (Self::Illustration, false) => ("DreamShaper", 128713),
            (Self::Illustration, true) => ("DreamShaper", 126688),
        }
    }
}
#[derive(Default)]
pub(super) struct Starter {
    pub(super) open: bool,
    request: u64,
    goal: Option<Goal>,
    xl: bool,
    loading: bool,
    root: PathBuf,
    free: Option<Result<u64>>,
    picks: Option<Result<Box<Picks>>>,
    include_lora: bool,
}

pub struct Picks {
    base: Model,
    lora: Option<Model>,
    popular: [bool; 2],
}
pub(super) struct Install {
    ids: Vec<u64>,
    initial: Generation,
}

pub(super) fn directory(root: &Path, kind: Kind) -> PathBuf {
    root.join(if kind == Kind::Lora {
        "LoRAs"
    } else {
        "Checkpoints"
    })
}
fn eligible(m: &Model, family: &str, kind: Kind) -> bool {
    m.family == family
        && m.kind == kind
        && m.installable()
        && catalog::valid_model_url(&m.source, &m.url)
        && m.bytes
            <= if kind == Kind::Lora {
                512 * 1024 * 1024
            } else {
                8 * 1024 * 1024 * 1024
            }
}
fn suitable(m: &Model) -> bool {
    let label = format!("{} {} {}", m.name, m.version, m.tags.join(" ")).to_lowercase();
    ![
        "inpaint",
        "refiner",
        "lightning",
        "turbo",
        "hyper",
        "nsfw",
        "nude",
        "porn",
        "fetish",
        "adult",
        "sexy",
        "celebrity",
        "celebs",
        "character lora",
        "cosplay",
        "real person",
        "lcm",
        "controlnet",
        "uncensored",
        "no vae",
    ]
    .iter()
    .any(|s| label.contains(s))
        && (m.kind != Kind::Lora
            || (m.triggers.is_empty()
                && ["lighting", "detail", "texture", "color grading", "shading"]
                    .iter()
                    .any(|s| label.contains(s))))
}

fn choose(
    sources: &[(String, Option<String>)],
    goal: Goal,
    xl: bool,
    kind: Kind,
) -> Result<(Model, bool)> {
    let family = if xl { "SDXL 1.0" } else { "SD 1.5" };
    let (query, version) = if kind == Kind::Checkpoint {
        goal.fallback(xl)
    } else {
        ("detail tweaker", if xl { 135867 } else { 62833 })
    };
    for (src, token) in sources {
        if let Ok(items) = catalog::monthly(src, goal.tag(), family, kind, token.as_deref())
            && let Some(m) = items
                .into_iter()
                .find(|m| eligible(m, family, kind) && suitable(m))
        {
            return Ok((m, true));
        }
        // Some tags have no monthly hits. Look up an exact standard version,
        // never silently accept a similarly named upload or a special sampler.
        if let Ok(items) = catalog::search(src, query, "All", kind, token.as_deref())
            && let Some(m) = items.into_iter().find(|m| {
                eligible(m, family, kind) && m.url.ends_with(&format!("?modelVersionId={version}"))
            })
        {
            return Ok((m, false));
        }
    }
    anyhow::bail!(
        "No verified match available. Try another style, Discover, or the small draft model."
    )
}

fn recommend(sources: &[(String, Option<String>)], goal: Goal, xl: bool) -> Result<Box<Picks>> {
    anyhow::ensure!(
        !sources.is_empty(),
        "Enable Civitai or Civitai.red in Discover to get automatic downloads."
    );
    thread::scope(|scope| {
        let adapter = scope.spawn(|| choose(sources, goal, xl, Kind::Lora));
        let (base, ranked) = choose(sources, goal, xl, Kind::Checkpoint)?;
        let lora = adapter
            .join()
            .ok()
            .and_then(Result::ok)
            .filter(|(l, _)| base.compatible(l) == Some(true));
        let popular = [ranked, lora.as_ref().is_some_and(|(_, r)| *r)];
        Ok(Box::new(Picks {
            base,
            lora: lora.map(|(l, _)| l),
            popular,
        }))
    })
}
fn display_model(ui: &mut Ui, m: &Model, monthly: bool) {
    ui.horizontal(|ui| {
        ui.add(Label::new(RichText::new(short(&m.name, 30)).strong()).truncate())
            .on_hover_text(format!(
                "{} · {} · {}\n{}",
                m.name, m.version, m.creator, m.license
            ));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            external_link(ui, "Terms", &m.url).on_hover_text(&m.license);
        });
    });
    hint(
        ui,
        format!(
            "{} · {} · {} · {}",
            m.source,
            short(&m.version, 16),
            bytes(m.bytes),
            if monthly {
                "Popular this month"
            } else {
                "Starter pick"
            }
        ),
    );
}

impl Studio {
    #[cfg(test)]
    pub(crate) fn starter_fixture(&mut self) {
        self.welcome_fixture();
        self.starter.open = true;
        self.starter.goal = Some(Goal::Illustration);
        self.starter.root = self.root.join("models");
        self.starter.include_lora = true;
        self.starter.free = Some(Ok(80 * 1024 * 1024 * 1024));
        let mut base = Model::default();
        base.name = "Illustration Studio".into();
        base.version = "Version 2.0".into();
        base.source = "Civitai".into();
        base.bytes = 2_000_000_000;
        let mut lora = base.clone();
        lora.name = "Fine detail".into();
        lora.bytes = 30_000_000;
        self.starter.picks = Some(Ok(Box::new(Picks {
            base,
            lora: Some(lora),
            popular: [false, true],
        })));
    }
    pub(super) fn begin_starter(&mut self) {
        self.starter = Starter {
            open: true,
            request: self.starter.request.wrapping_add(1),
            xl: self.vram >= 8192,
            include_lora: true,
            ..Default::default()
        };
        self.set_storage(
            self.s
                .model_root
                .clone()
                .unwrap_or_else(|| self.root.join("models")),
        );
    }
    pub(super) fn set_storage(&mut self, root: PathBuf) {
        self.starter.free = None;
        self.starter.root = root.clone();
        self.spawn(move || {
            let free = root
                .ancestors()
                .find(|p| p.is_dir())
                .context("Choose an available drive")
                .and_then(|p| Ok(fs2::available_space(p)?));
            Ok(Msg::StorageFree(root, free))
        });
    }
    pub(super) fn receive_space(&mut self, path: PathBuf, free: Result<u64>) {
        if self.starter.root == path {
            self.starter.free = Some(free);
        }
    }
    fn request_picks(&mut self, goal: Goal) {
        let s = &mut self.starter;
        s.request = s.request.wrapping_add(1);
        s.goal = Some(goal);
        s.loading = true;
        s.picks = None;
        let (id, xl) = (s.request, s.xl);
        let sources: Vec<_> = catalog::SOURCES
            .iter()
            .take(2)
            .enumerate()
            .filter(|(i, _)| self.s.discovery.enabled[*i])
            .map(|(_, src)| (src.to_string(), self.source_token(src)))
            .collect();
        self.spawn(move || Ok(Msg::Picks(id, recommend(&sources, goal, xl))));
    }
    pub(super) fn receive_picks(&mut self, id: u64, result: Result<Box<Picks>>) {
        if self.starter.open && self.starter.request == id {
            self.starter.loading = false;
            self.starter.picks = Some(result);
        }
    }
    pub(super) fn starter_card(&mut self, ui: &mut Ui) {
        let col = accent(self.s.view.theme);

        ui.horizontal_wrapped(|ui| {
            for (name, goal) in [
                ("Anime", Goal::Anime),
                ("Photos", Goal::Photo),
                ("Illustration", Goal::Illustration),
            ] {
                if pill(ui, name, self.starter.goal == Some(goal), col).clicked()
                    && !self.starter.loading
                {
                    self.request_picks(goal);
                }
            }
        });
        hint(ui, "Suggestions from your enabled Civitai sources.");
        ui.horizontal(|ui|{
            let s=&mut self.starter;
            let changed=ui.add_enabled(!s.loading,Checkbox::new(&mut s.xl,"Larger model · SDXL")).on_hover_text("For more detail on computers with plenty of graphics memory. Otherwise use the smaller SD 1.5 model.").changed();
            if changed && let Some(goal)=s.goal{self.request_picks(goal);}
        });
        rule(ui);
        if self.starter.loading {
            hint(ui, "Finding a compatible set…");
        }
        let mut change = false;
        let mut confirm = None;
        let s = &mut self.starter;
        match &s.picks {
            Some(Ok(picks)) => {
                section(ui, "Base model");
                display_model(ui, &picks.base, picks.popular[0]);
                let mut files = vec![&picks.base];
                if let Some(l) = &picks.lora {
                    ui.checkbox(&mut s.include_lora,"Include matching LoRA").on_hover_text("An optional adjustment to the look of your image. You can tune or remove it in Create.");
                    if s.include_lora {
                        display_model(ui, l, picks.popular[1]);
                        files.push(l);
                    }
                } else {
                    hint(ui, "No suitable LoRA found. The model works on its own.");
                }
                rule(ui);
                let total = files.iter().map(|m| m.bytes).sum::<u64>();
                ui.horizontal(|ui|{
                    change=ui.button("Change folder").clicked();
                    ui.add(Label::new(s.root.display().to_string()).truncate()).on_hover_text(format!("{}\nCreates Checkpoints and LoRAs here. Future model downloads use this location.",s.root.display()));
                });
                let enough = match &s.free {
                    Some(Ok(free)) => {
                        let ok = *free >= total + 128 * 1024 * 1024;
                        if ok {
                            hint(ui, format!("{} available", bytes(*free)));
                        } else {
                            ui.colored_label(
                                Color32::LIGHT_RED,
                                format!("Only {} free. Choose another drive.", bytes(*free)),
                            );
                        }
                        ok
                    }
                    Some(Err(_)) => {
                        hint(ui, "Can’t check space. Choose another folder.");
                        false
                    }
                    None => {
                        hint(ui, "Checking free space…");
                        false
                    }
                };
                let ready =
                    enough && self.s.gen_settings.model.as_os_str().is_empty() && self.cache_ready;
                if ui.add_enabled_ui(ready,|ui|primary(ui,&format!("Download & set up  ·  {}",bytes(total)),col)).inner.on_hover_text("Review the creator terms above. Files are verified and added to Create. Cancel in Queue.").clicked(){
                    confirm=Some(files.into_iter().cloned().collect::<Vec<_>>());
                }
            }
            Some(Err(err)) => {
                ui.colored_label(Color32::from_rgb(255, 196, 107), err.to_string());
                if ui.link("Try the draft model").clicked() {
                    self.starter_options();
                    ui.close();
                }
            }
            None => {}
        }
        if change {
            self.pick(Pick::Storage);
        }
        if let Some(files) = confirm
            && self.install_set(files)
        {
            ui.close();
        }
    }
    pub(super) fn starter_navigation(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if ui.link("Back").clicked() {
                self.starter.open = false;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .link("Choose my own")
                    .on_hover_text("Browse all families and enabled platforms in Discover.")
                    .clicked()
                {
                    self.starter.open = false;
                    self.discover_models(Kind::Checkpoint);
                    ui.close();
                }
            });
        });
    }

    fn install_set(&mut self, files: Vec<Model>) -> bool {
        if files.iter().any(|m| {
            self.s.jobs.iter().any(|j| {
                matches!(j.status, Status::Running | Status::Waiting)
                    && matches!(&j.task,Task::Download(t) if t.id()==m.id())
            })
        }) {
            self.starter.picks = Some(Err(anyhow::anyhow!("A selected file is already in Queue.")));
            return false;
        }
        self.s.model_root = Some(self.starter.root.clone());
        let mut ids = vec![];
        for m in files {
            let mut j = Job::new(Task::Download(Box::new(m.clone())), &self.s.jobs);
            j.model_directory = Some(directory(&self.starter.root, m.kind));
            ids.push(j.id);
            self.s.jobs.push(j);
        }
        self.live.cancel();
        self.starter_install = Some(Install {
            ids,
            initial: self.s.gen_settings.clone(),
        });
        self.s.page = Page::Create;
        self.say("Setting up your models · View or cancel downloads in Queue");
        self.save_state();
        self.ctx.request_repaint();
        true
    }

    pub(super) fn check_starter_install(&mut self) {
        let Some(set) = self.starter_install.take() else {
            return;
        };
        let mut ready = vec![];
        for &id in &set.ids {
            let Some(j) = self.s.jobs.iter().find(|j| j.id == id) else {
                return;
            };
            match j.status {
                Status::Waiting | Status::Running => {
                    self.starter_install = Some(set);
                    return;
                }
                Status::Done => {
                    if let Task::Download(expected) = &j.task
                        && let Some(m) = self.models.iter().find(|m| {
                            m.path.is_some()
                                && m.path == j.output
                                && m.sha256.eq_ignore_ascii_case(&expected.sha256)
                        })
                    {
                        ready.push(m.clone());
                    } else {
                        self.error("Check the installed file in Library before using it.");
                        return;
                    }
                }
                _ => {
                    for other in &mut self.s.jobs {
                        if set.ids.contains(&other.id) && other.status == Status::Waiting {
                            other.status = Status::Cancelled;
                        }
                    }
                    if ready.is_empty() {
                        self.error("Setup stopped. See Queue for details or retry.");
                        self.save_state();
                        return;
                    }
                    break;
                }
            }
        }
        let g = &mut self.s.gen_settings;
        if g.model != set.initial.model
            || g.loras != set.initial.loras
            || g.split_model
            || g.init.is_some()
        {
            self.say("Models installed in Library. Your current selection was kept.");
            return;
        }
        crate::presets::choose_checkpoint(g, &ready[0], &self.models);
        if let Some(m) = ready.get(1)
            && let Some(path) = &m.path
            && g.loras.len() < 32
            && !g.loras.iter().any(|l| l.path == *path)
        {
            g.loras.push(Lora {
                path: path.clone(),
                weight: 0.5,
            });
        }
        if ready.len() != set.ids.len() {
            self.warn("Base model ready. The optional LoRA didn’t finish. See Queue.");
        } else {
            self.say("Your model is ready · Describe an image in Create");
        }
        self.save_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Live provider metadata only. No weights are downloaded."]
    fn live_starter_pairs() -> Result<()> {
        for xl in [false, true] {
            for goal in [Goal::Anime, Goal::Photo, Goal::Illustration] {
                let p = recommend(&[("Civitai".into(), None)], goal, xl)?;
                let l = p.lora.as_ref().context("No matching adapter")?;
                println!(
                    "{goal:?} {} · {} / {} · {:?}",
                    p.base.family, p.base.name, l.name, p.popular
                );
                assert_eq!(p.base.compatible(l), Some(true));
                assert!(l.installable() && p.base.installable());
            }
        }
        Ok(())
    }

    fn file(kind: Kind, id: u64) -> Model {
        let mut m = Model::default();
        m.kind = kind;
        m.name = format!("Model {id}");
        m.source = "Civitai".into();
        m.version = "1".into();
        m.url = format!("https://civitai.com/models/{id}?modelVersionId={id}");
        m.download = format!("https://civitai.com/api/download/models/{id}");
        m.sha256 = format!("{id:064x}");
        m.bytes = 100;
        m.family = "SD 1.5".into();
        m
    }
    #[test]
    fn starter_is_opt_in_and_rejects_stale_replies() -> Result<()> {
        let d = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), d.path().into(), Instant::now())?;
        app.begin_starter();
        assert!(app.s.jobs.is_empty() && app.starter.goal.is_none());
        let old = app.starter.request;
        app.begin_starter();
        app.receive_picks(old, Err(anyhow::anyhow!("stale")));
        assert!(app.starter.picks.is_none());
        assert!(recommend(&[], Goal::Anime, false).is_err());
        let mut l = file(Kind::Lora, 10);
        assert!(eligible(&l, "SD 1.5", Kind::Lora));
        assert!(!eligible(&l, "SDXL 1.0", Kind::Lora));
        l.sha256.clear();
        assert!(!eligible(&l, "SD 1.5", Kind::Lora));
        Ok(())
    }
    #[test]
    fn starter_installs_in_chosen_folders_and_protects_later_user_choices() -> Result<()> {
        for chosen in [false, true] {
            let d = tempfile::tempdir()?;
            let mut app = Studio::new(&Context::default(), d.path().into(), Instant::now())?;
            app.begin_starter();
            let root = app.root.join("test-storage").join("BNO");
            app.set_storage(root.clone());
            let mut files = vec![file(Kind::Checkpoint, 1), file(Kind::Lora, 2)];
            assert!(app.install_set(files.clone()));
            assert_eq!(
                app.s.jobs[0].model_directory,
                Some(root.join("Checkpoints"))
            );
            assert_eq!(app.s.jobs[1].model_directory, Some(root.join("LoRAs")));
            app.s.gen_settings.prompt = "prompt edited while downloading".into();
            if chosen {
                app.s.gen_settings.model = "my model".into();
            }
            for (i, m) in files.iter_mut().enumerate() {
                let j = &mut app.s.jobs[i];
                j.status = Status::Done;
                j.output = Some(
                    j.model_directory
                        .as_ref()
                        .unwrap()
                        .join(format!("{}.safetensors", i)),
                );
                m.path = j.output.clone();
            }
            app.models = files;
            app.check_starter_install();
            assert_eq!(app.s.gen_settings.prompt, "prompt edited while downloading");
            if chosen {
                assert_eq!(app.s.gen_settings.model, PathBuf::from("my model"));
                assert!(app.s.gen_settings.loras.is_empty());
            } else {
                assert_eq!(
                    app.s.gen_settings.model,
                    root.join("Checkpoints/0.safetensors")
                );
                assert_eq!(
                    app.s.gen_settings.loras[0].path,
                    root.join("LoRAs/1.safetensors")
                );
            }
        }
        Ok(())
    }
    #[test]
    fn cancelled_or_failed_base_cancels_dependent_lora() -> Result<()> {
        let d = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), d.path().into(), Instant::now())?;
        app.begin_starter();
        app.install_set(vec![file(Kind::Checkpoint, 1), file(Kind::Lora, 2)]);
        app.s.jobs[0].status = Status::Failed;
        app.check_starter_install();
        assert_eq!(app.s.jobs[1].status, Status::Cancelled);
        assert!(app.s.gen_settings.model.as_os_str().is_empty());
        Ok(())
    }
}
