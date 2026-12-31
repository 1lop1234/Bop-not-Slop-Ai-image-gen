//! Welcome once per workspace. Probe a fixed list of paths. Reading models always
//! requires an explicit folder selection or a file drop.
use super::*;

#[derive(Default)]
pub(super) struct Welcome {
    pub(super) fresh: bool,
    pub(super) open: bool,
    folders: Vec<(String, PathBuf, bool)>,
}

fn candidates(roots: impl IntoIterator<Item = PathBuf>) -> Vec<(String, PathBuf)> {
    let mut found = vec![];
    let mut seen = HashSet::new();
    for root in roots {
        for (app, suffix) in [
            ("Forge", "stable-diffusion-webui-forge/models"),
            ("Forge", "webui_forge_cu121_torch231/webui/models"),
            ("Forge", "Forge/webui/models"),
            ("Forge", "Forge/models"),
            ("Forge Neo", "sd-webui-forge-classic/models"),
            ("Stable Diffusion", "stable-diffusion-webui/models"),
            ("ComfyUI", "ComfyUI/models"),
            ("ComfyUI", "ComfyUI_windows_portable/ComfyUI/models"),
        ] {
            let path = root.join(suffix);
            if path.is_dir()
                && let Ok(canonical) = path.canonicalize()
                && seen.insert(canonical)
            {
                found.push((app.to_owned(), path));
            }
        }
    }
    found
}

fn suggestions() -> Vec<(String, PathBuf)> {
    let Some(dirs) = directories::UserDirs::new() else {
        return vec![];
    };
    let home = dirs.home_dir();
    let mut roots = vec![home.to_owned(), home.join("AI")];
    roots.extend(
        [dirs.document_dir(), dirs.desktop_dir(), dirs.download_dir()]
            .into_iter()
            .flatten()
            .map(Path::to_owned),
    );
    #[cfg(windows)]
    roots.extend([PathBuf::from(r"C:\"), PathBuf::from(r"C:\AI")]);
    candidates(roots)
}

impl Welcome {
    pub(super) fn add(&mut self, label: String, path: PathBuf, selected: bool) {
        if let Some(entry) = self.folders.iter_mut().find(|f| f.1 == path) {
            entry.2 |= selected;
        } else {
            self.folders.push((label, path, selected));
        }
    }
}

impl Studio {
    pub(crate) fn open_welcome(&mut self) {
        self.s.welcome_seen = true;
        self.mark_changed();
        self.starter.open = false;
        self.welcome = Welcome {
            open: true,
            ..Default::default()
        };
        self.spawn(|| Ok(Msg::Suggested(suggestions())));
    }

    #[cfg(test)]
    pub(crate) fn welcome_fixture(&mut self) {
        self.welcome.open = true;
        self.welcome.fresh = false;
        self.welcome
            .add("ComfyUI".into(), "AI/ComfyUI/models".into(), false);
        self.welcome
            .add("Forge".into(), "AI/Forge/models".into(), false);
        self.s.page = Page::Create;
        self.s.workers.renderer = "sd-cli".into();
    }

    pub(super) fn first_launch(&mut self) {
        // Older workspaces get the same invitation over their saved page.
        // Engine installation and retry state are independent of this card.
        if !self.s.welcome_seen {
            if self.welcome.fresh {
                self.s.page = Page::Create;
            }
            self.open_welcome();
        }
    }

    fn renderer_status(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.missing(Slot::Renderer) {
                if ui.link("Locate missing engine").clicked() {
                    self.pick(Pick::Renderer);
                }
            } else if !self.s.workers.renderer.as_os_str().is_empty() {
                hint(
                    ui,
                    if self.checked(Slot::Renderer).is_some() {
                        "Image engine ready"
                    } else {
                        "Checking image engine…"
                    },
                );
            } else if let Some(job) = self.s.jobs.iter_mut().find(|job| {
                matches!(job.task, Task::AutoRenderer | Task::Renderer(_))
                    && matches!(job.status, Status::Running | Status::Waiting)
            }) {
                let active = self.active.as_ref().filter(|a| a.id == job.id);
                let pct = active
                    .map(|a| a.progress)
                    .filter(|&(_, total)| total > 0)
                    .map_or(String::new(), |(n, total)| {
                        format!("  ·  {}%", n.saturating_mul(100) / total)
                    });
                ui.label(
                    RichText::new(format!("Preparing image engine{pct}"))
                        .size(12.)
                        .color(MUTED),
                )
                .on_hover_text(
                    "This runs the image models you choose. You can switch engines in Setup.",
                );
                if ui.small_button("Cancel").clicked() {
                    if let Some(a) = active {
                        a.cancel.store(true, Ordering::Relaxed);
                    } else {
                        job.status = Status::Cancelled;
                        self.mark_changed();
                    }
                }
            } else if !bop_not_slop::generation::engines().is_empty() && self.s.setup_attempted {
                if ui.link("Prepare image engine").clicked() {
                    self.enqueue(Task::AutoRenderer);
                }
            } else {
                hint(ui, "Image engine");
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .link("Change engine")
                    .on_hover_text("Choose an engine in Setup or use your own compatible sd-cli.")
                    .clicked()
                {
                    self.engine_options(false);
                    ui.close();
                }
            });
        });
    }

    pub(super) fn welcome_card(&mut self, ctx: &Context) {
        if !self.welcome.open {
            return;
        }
        let col = accent(self.s.view.theme);
        let response = Modal::new(Id::new("welcome"))
            .area(Modal::default_area(Id::new("welcome")).default_height(ctx.screen_rect().height()-28.).fade_in(false))
            .frame(card().fill(PANEL).inner_margin(24))
            .show(ctx, |ui| {
                ui.set_width(390.);
                ui.set_max_height((ctx.screen_rect().height()-86.).max(220.));
                ui.horizontal(|ui| {
                    if self.starter.open{
                        ui.label(RichText::new("What would you like to make?").font(strong(20.)));
                    }else{
                        ui.label(RichText::new("Welcome to BNO").font(strong(24.)));
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if Icon::Close.button(ui, "Close").clicked() {
                            ui.close();
                        }
                    });
                });
                if self.starter.open {
                    ui.spacing_mut().item_spacing.y=if ctx.screen_rect().height()<700.{4.}else{7.};
                    let height=(ctx.screen_rect().height()-168.).max(150.);
                    ScrollArea::vertical().id_salt("starter-scroll").min_scrolled_height(height).max_height(height).auto_shrink([false,true]).show(ui,|ui|self.starter_card(ui));
                    self.starter_navigation(ui);
                    return;
                }
                if self.starter_install.is_none() && self.s.gen_settings.model.as_os_str().is_empty()
                    && primary(ui,"Set up for me",col).on_hover_text("Choose a style. Review a model and optional LoRA before downloading.").clicked(){
                    self.begin_starter();
                }
                hint(ui,"Already have models? Add them in place.");
                ui.add_space(4.);
                if !self.welcome.folders.is_empty() {
                    ScrollArea::vertical()
                        .id_salt("suggestions")
                        .max_height(138.)
                        .show(ui, |ui| {
                            for (label, path, checked) in &mut self.welcome.folders {
                                ui.push_id(&*path, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.checkbox(checked, label.as_str())
                                            .on_hover_text(path.display().to_string());
                                        ui.add(
                                            Label::new(
                                                RichText::new(path.display().to_string())
                                                    .color(MUTED)
                                                    .size(12.),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(path.display().to_string());
                                    });
                                });
                            }
                        });
                }
                let count = self.welcome.folders.iter().filter(|f| f.2).count();
                if !self.welcome.folders.is_empty() && ui.add_enabled_ui(count>0,|ui|primary(ui,"Add selected",col)).inner.clicked() {
                    let roots = self
                        .welcome
                        .folders
                        .iter()
                        .filter(|f| f.2)
                        .map(|f| f.1.clone())
                        .collect();
                    self.s.page = Page::Create;
                    self.scan_models(roots);
                    ui.close();
                }
                if Icon::FolderAdd
                    .full(ui, if self.welcome.folders.is_empty(){"Choose folder…"}else{"Browse elsewhere…"})
                    .on_hover_text("You can drop folders here too.")
                    .clicked()
                {
                    self.pick(Pick::WelcomeFolder);
                }
                if Icon::Spark
                    .full(ui, "Discover models")
                    .on_hover_text("Browse base models online. Downloads are optional.")
                    .clicked()
                {
                    self.discover_models(Kind::Checkpoint);
                    ui.close();
                }
                if self.s.gen_settings.model.as_os_str().is_empty()
                    && !self.models.iter().any(|m| m.kind == Kind::Checkpoint && m.path.is_some())
                    && ui.link("No models yet? Try the starter model")
                        .on_hover_text("Review the size and terms for quick 512 px drafts. Nothing downloads until you choose Download.")
                        .clicked()
                {
                    self.starter_options();
                    ui.close();
                }
                rule(ui);
                self.renderer_status(ui);
                ui.vertical_centered(|ui| {
                    if ui
                        .link("Skip for now")
                        .on_hover_text("Reopen this card from Setup.")
                        .clicked()
                    {
                        ui.close();
                    }
                });
            });
        if response.should_close() {
            self.welcome.open = false;
        }
    }

    pub(super) fn scan_models(&mut self, paths: Vec<PathBuf>) {
        let page = self.s.page;
        self.say("Indexing models in place…");
        self.scans += 1;
        self.spawn(move || {
            let file = paths.len() == 1 && paths[0].is_file();
            let mut models = Vec::new();
            let mut failures = vec![];
            let mut seen = HashSet::new();
            for path in paths {
                if !seen.insert(path.canonicalize().unwrap_or_else(|_| path.clone())) {
                    continue;
                }
                match catalog::scan_report(&path) {
                    Ok((items, warnings)) => {
                        catalog::merge(&mut models, items);
                        failures.extend(warnings);
                    }
                    Err(e) => failures.push(format!("{} · {e:#}", path.display())),
                }
            }
            Ok(Msg::Scanned(models, page, file, failures))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggestions_are_opt_in_and_limited_to_known_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for path in [
            "ComfyUI/models",
            "sd-webui-forge-classic/models",
            "unrelated/Forge/models",
        ] {
            fs::create_dir_all(root.join(path))?;
        }
        let roots = candidates([root.into(), root.into()]);
        assert_eq!(roots.len(), 2);
        let mut card = Welcome::default();
        for (label, path) in roots {
            card.add(label, path, false);
        }
        assert!(!card.folders.iter().any(|f| f.2));
        card.add("ComfyUI".into(), root.join("ComfyUI/models"), true);
        assert_eq!(card.folders.len(), 2);
        assert_eq!(card.folders.iter().filter(|f| f.2).count(), 1);
        Ok(())
    }

    fn click(app: &mut Studio, label: &str) {
        let ctx = app.ctx.clone();
        let mut ui_frame = |click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900., 620.))),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(eframe::egui::Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(eframe::egui::Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    });
                }
            }
            ctx.run(input, |ctx| app.draw(ctx))
                .shapes
                .into_iter()
                .find_map(|shape| match shape.shape {
                    Shape::Text(t) if t.galley.text() == label => {
                        Some(t.pos + t.galley.size() / 2.)
                    }
                    _ => None,
                })
        };
        ui_frame(None);
        ui_frame(None);
        let button = ui_frame(None).unwrap_or_else(|| panic!("{label} should be visible"));
        ui_frame(Some(button));
    }

    #[test]
    fn compact_welcome_can_always_leave_recommendations_before_downloading() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), tmp.path().into(), Instant::now())?;
        app.welcome_fixture();
        click(&mut app, "Set up for me");
        assert!(app.starter.open);
        app.starter_fixture();
        click(&mut app, "Back");
        assert!(!app.starter.open && app.welcome.open);
        assert!(app.s.jobs.is_empty());
        Ok(())
    }

    #[test]
    fn skip_stays_dismissed_until_reopened_from_setup() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let open = || Studio::new(&Context::default(), tmp.path().into(), Instant::now());
        let mut app = open()?;
        app.first_launch();
        click(&mut app, "Skip for now");
        app.first_launch();
        assert!(!app.welcome.open);
        assert_eq!(app.s.page, Page::Create);
        assert!(app.models.is_empty() && app.scans == 0);
        app.save_state();
        drop(app);

        let mut app = open()?;
        app.first_launch();
        assert!(!app.welcome.open);
        app.s.page = Page::Setup;
        click(&mut app, "Reopen welcome");
        assert!(app.welcome.open);
        click(&mut app, "Skip for now");
        assert!(!app.welcome.open);
        assert_eq!(app.s.page, Page::Setup);
        assert!(app.s.jobs.is_empty() && app.scans == 0);
        Ok(())
    }

    #[test]
    fn legacy_workspaces_get_one_invitation_without_resetting_setup() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let legacy = serde_json::json!({
            "page":"History",
            "setup_attempted":true,
            "trainer_v2_checked":true,
            "updates":{"automatic":false},
            "workers":{"renderer":"","trainer":"custom/trainer"},
            "gen_settings":{"prompt":"Saved prompt","seed":64},
            "favorites":["saved-model"]
        });
        fs::write(tmp.path().join("studio.json"), serde_json::to_vec(&legacy)?)?;
        for first in [true, false] {
            let mut app = Studio::new(&Context::default(), tmp.path().into(), Instant::now())?;
            app.first_launch();
            assert_eq!(app.welcome.open, first);
            if first {
                click(&mut app, "Skip for now");
            }
            app.first_launch();
            app.start_services();
            assert!(app.s.welcome_seen && !app.welcome.open);
            assert!(app.s.jobs.is_empty() && !app.checking_updates);
            assert_eq!(app.s.page, Page::History);
            assert_eq!(app.s.workers.trainer, Path::new("custom/trainer"));
            assert_eq!(app.s.gen_settings.prompt, "Saved prompt");
            assert_eq!(app.s.gen_settings.seed, 64);
            assert!(app.s.favorites.contains("saved-model"));
            app.save_state();
        }
        Ok(())
    }

    #[test]
    fn a_seen_card_stays_dismissed_after_workspace_recovery() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let open = || Studio::new(&Context::default(), tmp.path().into(), Instant::now());
        let mut app = open()?;
        app.first_launch();
        assert!(app.welcome.open && app.s.page == Page::Create);
        app.s.page = Page::Train;
        app.save_state();
        drop(app);
        for backup in [false, true] {
            if backup {
                fs::rename(
                    tmp.path().join("studio.json"),
                    tmp.path().join("studio.previous.json"),
                )?;
            }
            let mut app = open()?;
            app.first_launch();
            assert!(!app.welcome.open && app.s.page == Page::Train);
        }
        Ok(())
    }
}
