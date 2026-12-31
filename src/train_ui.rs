//! Workspace for choosing a training target, preparing the data and comparing runs.
mod base;
mod validation;
use crate::{
    app::{Page, Pick, Slot, Studio},
    icons,
    sky::*,
    studio::memory::Memory,
    ui::*,
};
use bop_not_slop::{
    generation::Lora,
    runtime::{Status, Task},
    training::{self, Goal, Preference, Training},
};
use eframe::egui::*;
use std::path::{Path, PathBuf};

fn symbol(p: &Painter, center: Pos2, goal: Goal, color: Color32) {
    let at = |x, y| center + vec2(x, y);
    let stroke = Stroke::new(1.65, color);
    match goal {
        Goal::Character => {
            p.circle_stroke(at(0., -4.), 4., stroke);
            p.add(Shape::line(
                vec![
                    at(-8., 8.),
                    at(-7., 5.),
                    at(-4., 3.),
                    at(4., 3.),
                    at(7., 5.),
                    at(8., 8.),
                ],
                stroke,
            ));
        }
        Goal::Style => {
            p.circle_stroke(at(0., 0.), 9., stroke);
            for (x, y) in [(-5., 0.), (-2., -4.), (3., -4.), (5., 0.)] {
                p.circle_filled(at(x, y), 1.35, color);
            }
            p.circle_stroke(at(0., 4.), 1.4, stroke);
        }
        Goal::Object => {
            p.add(Shape::closed_line(
                vec![
                    at(0., -9.),
                    at(8., -4.),
                    at(8., 5.),
                    at(0., 9.),
                    at(-8., 5.),
                    at(-8., -4.),
                ],
                stroke,
            ));
            p.add(Shape::line(vec![at(-8., -4.), center, at(8., -4.)], stroke));
            p.line_segment([center, at(0., 9.)], stroke);
        }
        Goal::Concept => {
            for (x, y) in [(0., 0.), (7., -7.)] {
                let r = if x == 0. { 8. } else { 3. };
                p.add(Shape::closed_line(
                    vec![
                        at(x, y - r),
                        at(x + r * 0.3, y - r * 0.3),
                        at(x + r, y),
                        at(x + r * 0.3, y + r * 0.3),
                        at(x, y + r),
                        at(x - r * 0.3, y + r * 0.3),
                        at(x - r, y),
                        at(x - r * 0.3, y - r * 0.3),
                    ],
                    stroke,
                ));
            }
        }
    }
}

fn goals(ui: &mut Ui, settings: &mut Training, c: Color32) {
    let width = ((ui.available_width() - 3. * ui.spacing().item_spacing.x) / 4.).floor();
    ui.horizontal(|ui| {
        for goal in Goal::ALL {
            let (r, mut response) = ui.allocate_exact_size(vec2(width, 54.), Sense::click());
            if response.clicked() && goal != settings.goal {
                settings.choose_goal(goal);
                response.mark_changed();
            }
            let selected = settings.goal == goal;
            response.widget_info(|| {
                WidgetInfo::selected(
                    WidgetType::RadioButton,
                    ui.is_enabled(),
                    selected,
                    goal.label(),
                )
            });
            let focus = response.has_focus() || response.hovered();
            let ink = if selected || focus { c } else { MUTED };
            let p = ui.painter();
            p.rect(r, 13, PANEL, Stroke::NONE, StrokeKind::Inside);
            let alpha = if selected {
                0.13
            } else if focus {
                0.07
            } else {
                0.
            };
            p.rect(
                r,
                13,
                c.gamma_multiply(alpha),
                Stroke::new(1., if selected || focus { c } else { LINE }),
                StrokeKind::Inside,
            );
            let center = r.left_center() + vec2(21., 0.);
            symbol(p, center, goal, ink);
            p.text(
                center + vec2(18., 0.),
                Align2::LEFT_CENTER,
                goal.label(),
                strong(14.),
                if selected { c } else { TEXT },
            );
            if selected && width > 142. {
                p.circle_filled(r.right_center() - vec2(15., 0.), 3., c);
            }
            if response.has_focus() {
                response.show_tooltip_text(goal.guide());
            } else {
                response
                    .on_hover_text(goal.guide())
                    .on_hover_cursor(CursorIcon::PointingHand);
            }
        }
    });
}

fn base_name(base: &str) -> &'static str {
    match base {
        "sd15" => "SD 1.5",
        "sd21" => "SD 2.1",
        _ => "SDXL",
    }
}

fn parameters(ui: &mut Ui, t: &mut Training) -> bool {
    ui.label("Trigger phrase");
    ui.add(
        TextEdit::singleline(&mut t.trigger)
            .desired_width(f32::INFINITY)
            .hint_text("A unique word or phrase"),
    )
    .on_hover_text("Use this phrase in Create to summon the trained LoRA.");
    ui.checkbox(&mut t.captions, "Use per-image captions")
        .on_hover_text("Use project edits, then original .txt captions. Missing captions use only the trigger. Requires the Bop trainer.");
    rule(ui);
    ui.label("Preference");
    ComboBox::from_id_salt("training-preference")
        .icon(icons::combo_arrow)
        .selected_text(t.preference.label())
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for preset in Preference::ALL {
                if ui
                    .selectable_label(t.preference == preset, preset.label())
                    .on_hover_text(match preset {
                        Preference::Quick => "Small crops and two repeats to test the pipeline.",
                        Preference::Balanced => "Goal-specific starting values at 512 pixels.",
                        Preference::Thorough => {
                            "More capacity and more checkpoints. Watch for overfitting."
                        }
                        Preference::Custom => "Keep current values and adjust individual controls.",
                    })
                    .clicked()
                {
                    t.apply_preference(preset);
                }
            }
        });
    hint(
        ui,
        format!(
            "{} px   ·   Rank {}   ·   {} repeats",
            t.effective_size(),
            t.rank,
            t.repeats
        ),
    );
    let mut pick = false;
    CollapsingHeader::new("Advanced")
        .icon(icons::disclosure)
        .id_salt("advanced-training")
        .show(ui, |ui| {
            ui.spacing_mut().slider_width = (ui.available_width() - 97.).clamp(65., 128.);
            let repeats = ui
                .add(Slider::new(&mut t.repeats, 1..=100).text("Repeats"))
                .changed();
            let rank = ui
                .add(Slider::new(&mut t.rank, 1..=64).text("Rank"))
                .on_hover_text("Higher ranks increase capacity and memory use.")
                .changed();
            let size = ui
                .add(
                    Slider::new(&mut t.size, 128..=1024)
                        .step_by(64.)
                        .text("Pixels"),
                )
                .on_hover_text("Smaller crops can save memory and lose detail.")
                .changed();
            if t.effective_size() < t.size {
                ui.label(
                    RichText::new(format!("Capped at {} px", t.effective_size()))
                        .size(12.)
                        .color(MUTED),
                )
                .on_hover_text("Turn off Smaller crops in VRAM to restore this size.");
            }
            let rate = ui
                .horizontal(|ui| {
                    ui.label("Learning rate");
                    ui.add(
                        DragValue::new(&mut t.lr)
                            .speed(0.000001)
                            .fixed_decimals(7)
                            .range(0.0000001..=0.01),
                    )
                    .changed()
                })
                .inner;
            if repeats || rank || size || rate {
                t.preference = Preference::Custom;
            }
            if t.resume.is_none() {
                pick = optional_file(ui, "Resume weights", &mut t.resume);
            }
        });
    if t.resume.is_some() {
        pick = optional_file(ui, "Resume", &mut t.resume);
    }
    pick
}

impl Studio {
    pub fn train(&mut self, ctx: &Context) {
        let c = accent(self.s.view.theme);
        let width = (ctx.available_rect().width() * 0.265).clamp(285., 316.);
        show_panel(ctx, false, width, "training", |ui| {
            section(ui, "Train LoRA");
            title(ui, self.s.training.goal.label());
            ui.add_space(3.);
            let unsupported = self.training_base(ui);
            let trainer_missing = self.missing(Slot::Trainer);
            let mut base_issue = None;
            if self.s.training.checkpoint.is_some() && !unsupported {
                if let Some(info) = self.checked(Slot::Training) {
                    if let Some(size) = info.size {
                        let amount = training::scratch_bytes(size);
                        let space = match info.free {
                            Some(free) => {
                                format!("{} needed · {} free", bytes(amount), bytes(free))
                            }
                            None => format!("{} temporary space needed", bytes(amount)),
                        };
                        ui.label(RichText::new(space).color(MUTED).size(12.))
                            .on_hover_text("The selected model is copied into private training files. Keep extra room for samples and checkpoints.");
                        if info.free.is_some_and(|n| n < amount) {
                            base_issue = Some("Free up space for the training copy.");
                        }
                    } else {
                        base_issue = Some(
                            "Training base unavailable. Reconnect the drive or choose a file above.",
                        );
                    }
                    if let Some(reason) = base_issue {
                        ui.colored_label(Color32::LIGHT_RED, reason);
                        if ui.link("Check again").clicked() {
                            self.recheck(Slot::Training);
                        }
                    }
                } else {
                    let checking = "Checking training base…";
                    hint(ui, checking);
                    base_issue = Some(checking);
                }
            }
            if parameters(ui, &mut self.s.training) {
                self.pick(Pick::Resume);
            }
            self.validation_options(ui);
            rule(ui);
            let memory = Memory::from_studio(self);
            let t = &mut self.s.training;
            let count = self.data.as_ref().map_or(0, |d| t.sample_count(d));
            let steps = count.saturating_mul(t.repeats as usize);
            row(ui, "Training steps", &steps.to_string());
            let worker = filename(&self.s.workers.trainer);
            memory.training(ui, t, count, &self.s.workers.trainer);
            if trainer_missing {
                ui.colored_label(Color32::LIGHT_RED, "Trainer unavailable");
                if full(ui, "Locate trainer").clicked() {
                    self.pick(Pick::Trainer);
                }
                ui.horizontal(|ui| {
                    if ui.link("Check again").clicked() {
                        self.recheck(Slot::Trainer);
                    }
                    if ui.link("Install a trainer").clicked() {
                        self.engine_options(true);
                    }
                });
            } else if worker.is_empty() {
                if self.installing(true) {
                    hint(ui, "Preparing your trainer…");
                } else {
                    if !training::ENGINE_INFO.is_empty()
                        && full(ui, "Install trainer")
                            .on_hover_text(training::ENGINE_INFO)
                            .clicked()
                    {
                        self.enqueue(Task::AutoTrainer);
                    }
                    if ui
                        .link("Choose another trainer")
                        .on_hover_text("Select a compatible trainer in Setup.")
                        .clicked()
                    {
                        self.engine_options(true);
                    }
                }
            } else {
                ui.add(Label::new(RichText::new(format!("Trainer   ·   {worker}")).color(MUTED).size(12.)).truncate())
                    .on_hover_text(if matches!(worker.as_str(), "bop-trainer" | "bop-trainer.exe" | "bop-trainer-v2" | "bop-trainer-v2.exe") {
                        "CPU training can take a long time and may exceed the RAM estimate. Start with SD 1.5 and Quick."
                    } else {self.hardware.as_str()});
                let blocked = if unsupported {
                    Some(
                        "Choose a complete local SD 1.5, SD 2.1 or SDXL checkpoint, or a standard base.",
                    )
                } else if base_issue.is_some() {
                    base_issue
                } else if let Some(reason) = t.worker_error(&self.s.workers.trainer) {
                    Some(reason)
                } else if t.sample_checkpoints
                    && (self.s.workers.renderer.as_os_str().is_empty()
                        || !self.models.iter().any(|m| {
                            validation::compatible(&t.base, m) && m.path == t.sample_model
                        }))
                {
                    Some("Add a matching checkpoint and renderer, or turn off checkpoint samples.")
                } else if count < 3 {
                    Some("Include at least three images.")
                } else if t.trigger.trim().is_empty() {
                    Some("Enter a trigger phrase.")
                } else if t.force_cpu && !training::supports_cpu_override(&self.s.workers.trainer) {
                    Some("Disable Force CPU in VRAM or select a BNO trainer.")
                } else if t.captions && worker.starts_with("plakat-v") {
                    Some("Choose the Bop trainer or turn off per-image captions.")
                } else {
                    None
                };
                let clicked = ui
                    .add_enabled_ui(blocked.is_none(), |ui| primary(ui, "Train LoRA", c))
                    .inner
                    .clicked();
                if let Some(reason) = blocked
                    && blocked != base_issue
                {
                    hint(ui, reason);
                }
                if clicked {
                    self.enqueue(Task::Train(Box::new(self.s.training.clone())));
                }
            }
            if self.active.is_some() && ui.link("Open queue").clicked() {
                self.s.page = Page::Queue;
            }
            self.checkpoints(ui);
            if !self.s.training.folder.as_os_str().is_empty() && full(ui,"Export dataset.toml")
                .on_hover_text("Kohya config for the original folder, original captions and current repeats. Does not export BNO edits, crops or exclusions.").clicked() {
                self.pick(Pick::Kohya(Box::new(self.s.training.clone())));
            }
        });
        CentralPanel::default().frame(Frame::new().inner_margin(Margin {left:16,right:6,top:4,bottom:12})).show(ctx,|ui| {
            goals(ui,&mut self.s.training,c);
            ui.add_space(3.);
            card().show(ui,|ui| {
                ui.set_min_size(ui.available_size());
                ui.horizontal_wrapped(|ui| {
                    let folder = &self.s.training.folder;
                    if folder.as_os_str().is_empty() {
                        title(ui,"Training images");
                    } else {
                        ui.label(RichText::new(short(&filename(folder),25)).font(strong(17.))).on_hover_text(folder.display().to_string());
                        if let Some(d) = &self.data {
                            hint(ui,format!("{} images",d.samples.len()));
                            if !d.warnings.is_empty() {
                                ui.menu_button(format!("Review · {}",d.warnings.len()), |ui| {
                                    ui.set_max_width(325.);
                                    ScrollArea::vertical().max_height(200.).show(ui,|ui| {
                                        for warning in &d.warnings { ui.add(Label::new(warning).wrap()); }
                                    });
                                });
                            }
                        }
                        if ui.button("Rescan").clicked() {self.inspect();}
                    }
                    self.review_tools(ui);
                    if ui.button("Choose folder").on_hover_text("Use any folder with at least three JPG, PNG or WebP images. Original files stay untouched.").clicked() {
                        self.pick(Pick::Dataset);
                    }
                });
                self.sample_strip(ui);
                rule(ui);
                self.caption_grid(ui);
            });
        });
    }

    fn checkpoints(&mut self, ui: &mut Ui) {
        let mut choice = None;
        let folder = &self.s.training.folder;
        let mut runs = self
            .s
            .jobs
            .iter()
            .rev()
            .filter_map(|job| match &job.task {
                Task::Train(t)
                    if &t.folder == folder
                        && matches!(
                            job.status,
                            Status::Done | Status::Interrupted | Status::Failed | Status::Cancelled
                        ) =>
                {
                    Some((job, t.as_ref()))
                }
                _ => None,
            })
            .peekable();
        if runs.peek().is_none() {
            return;
        }
        ui.menu_button("Test or resume LoRA",|ui| {
            ui.set_min_width(194.);
            ScrollArea::vertical().max_height(245.).show(ui,|ui| {
                for (job,t) in runs {
                    let id=ui.id().with(("checkpoints", job.id));
                    let mut list=ui.data(|d|d.get_temp::<Vec<(u32,PathBuf)>>(id));
                    if list.is_none() {
                        let entries = checkpoint_files(&self.root.join("runs").join(job.id.to_string()), &t.base);
                        ui.data_mut(|d|d.insert_temp(id,entries.clone()));
                        list=Some(entries);
                    }
                    let entries=list.unwrap_or_default();
                    ui.label(RichText::new(format!("{}   ·   {}",short(&t.trigger,16),t.checkpoint.as_deref().map(|p|base::title(p,18)).unwrap_or_else(||base_name(&t.base).into()))).font(strong(13.))).on_hover_text(format!("Run {}\n{}",job.id,t.goal.validation(&t.trigger)));
                    if let Some(path)=job.output.as_ref() {
                        if ui.button("Test final LoRA").clicked() {
                            choice=Some((t,path.clone(),false));
                        }
                    } else if entries.is_empty() {hint(ui,"No saved weights");}
                    for (step,path) in entries {
                        ui.horizontal(|ui| {
                            hint(ui,format!("Step {step}"));
                            if ui.button("Test").on_hover_text(t.goal.validation(&t.trigger)).clicked() {
                                choice=Some((t,path.clone(),false));
                            }
                            let state=path.with_extension("bnostate").is_file();
                            if ui.button(if state {"Resume state"} else {"Resume"}).on_hover_text(if state {"Restore paired adapter and optimizer state with your v2 trainer."}else{"Restore weights only. Optimizer starts fresh."}).clicked() {
                                choice=Some((t,path,true));
                            }
                        });
                    }
                    rule(ui);
                }
            });
            if choice.is_some() {ui.close();}
        });
        if let Some((settings, path, resume)) = choice {
            if resume {
                if self.s.training.excluded != settings.excluded
                    || self.s.training.edits != settings.edits
                    || self.s.training.focal != settings.focal
                {
                    self.error("Project edits differ from this run. Restore them or choose weights in Advanced.");
                    return;
                }
                self.s.training = settings.clone();
                self.s.training.resume = Some(path);
                self.say(
                    "Checkpoint selected. Keep the training images and their order unchanged.",
                );
            } else {
                let base = settings.base.clone();
                let prompt = settings.goal.validation(&settings.trigger);
                self.stage_test(&base, settings.checkpoint.clone(), prompt, path);
            }
        }
    }

    fn stage_test(
        &mut self,
        base: &str,
        trained_on: Option<PathBuf>,
        prompt: String,
        path: PathBuf,
    ) {
        use bop_not_slop::generation::Generation;
        let mut choices = self
            .models
            .iter()
            .filter(|m| validation::compatible(base, m))
            .filter_map(|m| m.path.as_ref());
        let model = trained_on
            .or_else(|| {
                choices
                    .clone()
                    .find(|p| **p == self.s.gen_settings.model)
                    .or_else(|| choices.next())
                    .cloned()
            })
            .unwrap_or_default();
        let base = base_name(base);
        let edge = if base == "SDXL" { 1024 } else { 512 };
        let previous = &self.s.gen_settings;
        let g = Generation {
            model,
            prompt,
            width: edge,
            height: edge,
            loras: vec![Lora { path, weight: 0.8 }],
            low_memory: previous.low_memory,
            backend: previous.backend.clone(),
            vram_gb: previous.vram_gb,
            threads: previous.threads,
            ..Generation::default()
        };
        let choose = g.model.as_os_str().is_empty();
        self.s.snapshot = Some(std::mem::replace(&mut self.s.gen_settings, g));
        self.s.viewing = None;
        self.s.parent = None;
        self.show_source = false;
        self.boxes.clear();
        self.s.page = Page::Create;
        if choose {
            self.say(format!(
                "LoRA test ready. Choose a matching {base} checkpoint."
            ));
        } else {
            self.say("LoRA test ready. Generate to compare with the same seed.");
        }
    }
}

fn checkpoint_files(path: &Path, base: &str) -> Vec<(u32, PathBuf)> {
    let prefix = format!("style-{base}-step");
    let mut files = Vec::new();
    let Ok(entries) = path.read_dir() else {
        return files;
    };
    for entry in entries.flatten() {
        let file = entry.file_name();
        if let Some(step) = file
            .to_str()
            .and_then(|s| s.strip_prefix(&prefix))
            .and_then(|s| s.strip_suffix(".safetensors"))
            .and_then(|s| s.parse::<u32>().ok())
            && step > 0
            && entry.file_type().is_ok_and(|t| t.is_file())
        {
            files.push((step, entry.path()));
        }
    }
    files.sort_unstable_by_key(|v| v.0);
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_matching_numbered_weights_are_offered() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        for name in [
            "style-sd15-step11.safetensors",
            "style-sd15-step2.safetensors",
            "style-sdxl-step3.safetensors",
            "style-sd15-step4.safetensors.part",
            "style-sd15.safetensors",
        ] {
            std::fs::write(root.path().join(name), [])?;
        }
        let checkpoints = checkpoint_files(root.path(), "sd15");
        assert_eq!(
            checkpoints.iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![2, 11]
        );
        Ok(())
    }
}
