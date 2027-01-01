mod adetailer;
mod character;
pub(crate) mod detector_folders;
fn render_phase(a: &Active) -> &'static str {
    let (done, total) = a.progress;
    if a.saving {
        "Saving image…"
    } else if total == 0 {
        "Preparing model…"
    } else if done == 0 {
        "Loading model · waiting for first step"
    } else if done >= total {
        "Finishing image…"
    } else if a.remaining.is_none() {
        "Timing first steps…"
    } else {
        "Generating…"
    }
}
mod effects;
pub(crate) mod memory;
mod models;
pub(crate) mod variations;
use crate::{
    app::*,
    icons::{self, Icon},
    sky::*,
    ui::*,
};
use bop_not_slop::{
    export::Format,
    generation::{self, Generation},
    runtime::*,
};
use eframe::egui::*;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retry {
    Exact,
    WithoutRejected,
    WithoutLoras,
}

impl Retry {
    fn task(self, job: &Job) -> Option<Task> {
        let mut task = job.task.clone();
        if self != Self::Exact {
            let (index, _) = job.rejected_lora()?;
            let Task::Generate(g, _) = &mut task else {
                return None;
            };
            if self == Self::WithoutRejected {
                g.loras.remove(index);
            } else {
                g.loras.clear();
            }
        }
        Some(task)
    }
}

impl Studio {
    fn export_menu(&mut self, ui: &mut Ui, path: &std::path::Path, wide: bool) {
        let button = if wide {
            Icon::Download.full(ui, "Export image")
        } else {
            Icon::Download.action(ui, "Export")
        };
        let button =
            button.on_hover_text("PNG, WebP, JPEG, TIFF or BMP. Generation settings stay private.");
        Popup::menu(&button)
            .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.set_width(204.);
                ui.checkbox(&mut self.save_to_pictures, "Save to Pictures")
                    .on_hover_text("Choose a format to save a new copy in Pictures/BNO without a dialog. Applies until you quit.");
                ui.separator();
                let mut quality = self.s.jpeg_quality.unwrap_or(92).clamp(1, 100);
                for (format, help) in [
                    (Format::Png, "Lossless. Supports transparency."),
                    (
                        Format::WebP,
                        "Lossless WebP. Keeps transparency and full resolution.",
                    ),
                    (Format::Tiff, "Lossless TIFF for editing."),
                    (Format::Bmp, "Uncompressed bitmap. Larger files."),
                    (
                        Format::Jpeg(quality),
                        "Smaller, lossy image. Transparent areas become white.",
                    ),
                ] {
                    if full(ui, format.label()).on_hover_text(help).clicked() {
                        ui.close();
                        self.pick(Pick::Export(path.to_owned(), format));
                    }
                }
                ui.spacing_mut().slider_width = 84.;
                if ui
                    .add(Slider::new(&mut quality, 1..=100).text("JPEG quality"))
                    .changed()
                {
                    self.s.jpeg_quality = Some(quality);
                }
            });
    }

    fn retry_mismatches(&self, task: &Task) -> Vec<(PathBuf, PathBuf, String)> {
        let Task::Generate(g, _) = task else {
            return vec![];
        };
        let Some(base) = self
            .models
            .iter()
            .find(|m| m.path.as_ref() == Some(&g.model))
        else {
            return vec![];
        };
        g.loras
            .iter()
            .filter(|l| l.weight != 0.)
            .filter_map(|l| {
                let model = self
                    .models
                    .iter()
                    .find(|m| m.path.as_ref() == Some(&l.path))?;
                self.needs_lora_review(model, base).then(|| {
                    (
                        l.path.clone(),
                        g.model.clone(),
                        format!(
                            "{} ({})  +  {} ({})",
                            model.name, model.family, base.name, base.family
                        ),
                    )
                })
            })
            .collect()
    }

    fn retry_job(&mut self, id: u64, retry: Retry, approve: bool) {
        self.retry_review = None;
        let Some(job) = self.s.jobs.iter().find(|j| {
            j.id == id
                && matches!(
                    j.status,
                    Status::Interrupted | Status::Cancelled | Status::Failed
                )
        }) else {
            return;
        };
        let Some(task) = retry.task(job) else { return };
        if let Task::Generate(g, _) = &task
            && g.loras.iter().any(|l| l.weight != 0.)
            && !self.cache_ready
        {
            self.error("Wait for the library to load before retrying a LoRA job.");
            return;
        }
        let mismatch = self.retry_mismatches(&task);
        if !mismatch.is_empty() && !approve {
            self.retry_review = Some((id, retry));
            return;
        }
        let (group, dir, target) = (
            job.variation_group,
            job.model_directory.clone(),
            job.detail_target,
        );
        let len = self.s.jobs.len();
        for (adapter, base, _) in mismatch {
            self.lora_trials.insert(adapter, base);
        }
        self.enqueue(task);
        if let Some(new) = self.s.jobs.get_mut(len) {
            new.variation_group = group;
            new.detail_target = target;
            if dir.is_some() {
                new.model_directory = dir;
            }
            self.mark_changed();
        }
    }

    fn retry_dialog(&mut self, ctx: &Context) {
        let Some((id, retry)) = self.retry_review else {
            return;
        };
        let Some(task) = self
            .s
            .jobs
            .iter()
            .find(|j| j.id == id)
            .and_then(|j| retry.task(j))
        else {
            self.retry_review = None;
            return;
        };
        let pairs = self.retry_mismatches(&task);
        let mut approve = false;
        let dialog=Modal::new(Id::new("review-saved-pair")).frame(card().fill(PANEL)).show(ctx,|ui|{
            ui.set_width(350.);
            title(ui,"Review saved LoRAs");
            hint(ui,"This job uses different model families. Some LoRAs may fail to load or have no effect.");
            ScrollArea::vertical().max_height(208.).show(ui,|ui|{
                for (adapter,base,label) in &pairs {
                    ui.label(label).on_hover_text(format!("{}\n{}",adapter.display(),base.display()));
                }
            });
            ui.horizontal(|ui|{
                if ui.button("Cancel").clicked(){ui.close();}
                if ui.button("Try anyway").on_hover_text("Allow the saved pairings for this session. Your current canvas stays as it is.").clicked(){approve=true;}
            });
        });
        if approve {
            self.retry_job(id, retry, true);
        } else if dialog.should_close() {
            self.retry_review = None;
        }
    }

    pub fn queue(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        CentralPanel::default().frame(Frame::new().inner_margin(22)).show(ctx,|ui|{
            ui.heading("Queue");
            hint(ui,"One job runs at a time to limit memory pressure. An interrupted job waits for your approval to retry.");
            if self.s.jobs.is_empty(){hint(ui,"No jobs yet. Create an image or add a model to begin.");}
            let mut stop=false;
            let mut retry=None;let mut open=None;let mut review=None;let mut use_item=None;
            let current=self.current_checkpoint().cloned();
            let models=&self.models;
            ScrollArea::vertical().show(ui,|ui|{
                for j in self.s.jobs.iter_mut().rev(){
                    card().show(ui,|ui|{
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui|{
                            ui.label(RichText::new(format!("{:?}",j.status)).color(if j.status==Status::Failed{Color32::LIGHT_RED}else{col}));
                            title(ui,&j.task.title());
                            if let Some(batch)=j.batch {hint(ui,format!("Batch · {} / {}",batch.number,batch.count));}
                            if j.millis>0{hint(ui,format!("{:.2} s",j.millis as f64/1e3));}
                            if let Some((slot, g)) = j.rejected_lora() {
                                if ui.button(format!("Retry without LoRA #{}",slot+1))
                                    .on_hover_text("Skip only this LoRA for a new render. Your Create settings stay unchanged.").clicked() {
                                    retry=Some((j.id,Retry::WithoutRejected));
                                }
                                if g.loras.iter().filter(|l| l.weight != 0.).count()>1 && ui.button("Retry without LoRAs")
                                    .on_hover_text("Keep the prompt, seed and model. Skip all LoRAs for this render only.").clicked() {
                                    retry=Some((j.id,Retry::WithoutLoras));
                                }
                            }
                            if matches!(j.status,Status::Interrupted|Status::Cancelled|Status::Failed)&&ui.button("Retry").on_hover_text("Repeat the original job unchanged.").clicked(){retry=Some((j.id, Retry::Exact));}
                            if j.status==Status::Waiting&&ui.button("Remove").clicked(){j.status=Status::Cancelled;
                                if let Task::Generate(_,Some(parent))=j.task {review=Some(parent);}
                            }
                            if let Some(out)=&j.output{
                                if j.status==Status::Done && matches!(&j.task,Task::Download(_)|Task::Train(_)|Task::Weight(_))
                                    && let Some(m)=models.iter().find(|m|m.path.as_ref()==Some(out) && m.kind!=bop_not_slop::catalog::Kind::Other)
                                    && !matches!(&j.task,Task::Download(expected) if !expected.sha256.eq_ignore_ascii_case(&m.sha256)) {
                                    let conflict=m.kind==bop_not_slop::catalog::Kind::Lora && current.as_ref().is_some_and(|base|m.compatible(base)==Some(false));
                                    if ui.button(if conflict {"Review in Create"}else{"Use in Create"}).on_hover_text(&m.name).clicked(){use_item=Some(m.clone());}
                                }
                                if ui.button("Show folder").clicked(){open=out.parent().map(|d|d.to_owned());}
                                if matches!(j.task,Task::Generate(..))&&ui.button("View image").clicked(){self.s.viewing=Some(j.id);self.show_source=false;self.s.page=Page::Create;}
                            }
                        });
                        if j.note.starts_with("Engine stopped (") && let Some(message)=j.lora_message(models) {
                            ui.label(message);
                        } else if !j.note.is_empty(){ui.label(&j.note);}
                        if let Some(active)=&self.active&&active.id==j.id{
                            if matches!(j.task,Task::Generate(..)){hint(ui,render_phase(active));}
                            let (a,b)=active.progress;
                            ui.horizontal_wrapped(|ui|{
                                if matches!(j.task,Task::Generate(..)) {
                                    if ui.button(if j.batch.is_some() {"Interrupt batch"} else {"Interrupt"}).clicked() {stop=true;}
                                } else if ui.button("Cancel").clicked(){active.cancel.store(true,Ordering::Relaxed);}
                                if b>0{
                                    ui.add(ProgressBar::new((a as f32/b as f32).min(1.)).desired_width(260.).show_percentage().fill(col));
                                    if active.copying_base {
                                        hint(ui,format!("Copying training base · {} / {}", bytes(a),bytes(b)));
                                    }else{hint(ui,format!("{a} / {b}"));}
                                }else if !matches!(j.task,Task::Generate(..)){hint(ui,"Preparing or waiting for the engine");}
                                hint(ui,format!("{:.1} s",active.start.elapsed().as_secs_f32()));
                                if let Some(eta) = active.remaining {
                                    let seconds = eta.as_secs().max(1);
                                    let time = if seconds >= 3600 {
                                        format!("{} h {} min", seconds/3600, (seconds/60)%60)
                                    } else if seconds >= 60 {
                                        format!("{} min {} s", seconds/60, seconds%60)
                                    } else { format!("{seconds} s") };
                                    ui.label(format!("~{time} left")).on_hover_text("Estimate from completed steps in this run. Saving and verification may take longer.");
                                }
                            });
                        }
                    });
                }
            });
            if stop { self.interrupt_render(); }
            if let Some(parent)=review{self.check_samples(parent);}
            if let Some((id,mode))=retry{self.retry_job(id,mode,false);}
            if let Some(m)=use_item{self.use_model(&m);}
            if let Some(p)=open{self.open(p);}
        });
        self.retry_dialog(ctx);
    }
    pub fn open(&self, p: PathBuf) {
        self.spawn(move || {
            open::that(p)?;
            Ok(Msg::Note("Opened folder".into()))
        });
    }
}

impl Studio {
    fn out(&self, id: Option<u64>) -> Option<PathBuf> {
        let id = id?;
        self.s.jobs.iter().find(|j| j.id == id)?.output.clone()
    }
    pub fn submit(&mut self) {
        let mut g = self.s.gen_settings.clone();
        if self.validate_render(&g).is_some()
            && self.save_regions(&mut g, &self.boxes.clone()).is_some()
        {
            let count = self.batch_count.clamp(1, 100);
            if count == 1 {
                self.enqueue(Task::Generate(Box::new(g), self.s.parent));
                return;
            }
            // Save one immutable recipe per output. Even a large batch only
            // uses the memory required by a single render at a time.
            self.live.cancel();
            let mut batch_id = None;
            for number in 1..=count {
                let task = Task::Generate(Box::new(g.clone()), self.s.parent);
                let mut job = Job::new(task, &self.s.jobs);
                job.batch = Some(Batch {
                    id: *batch_id.get_or_insert(job.id),
                    number,
                    count,
                });
                self.s.jobs.push(job);
                g.seed = g.seed.wrapping_add(1);
            }
            self.say(format!("Queued {count} images"));
            self.save_state();
            self.ctx.request_repaint();
        }
    }

    pub(crate) fn cancel_pending_batch(&mut self, id: u64) {
        for job in &mut self.s.jobs {
            if job.status == Status::Waiting && job.batch.is_some_and(|b| b.id == id) {
                job.status = Status::Cancelled;
                job.note = "Batch stopped. Retry this image separately.".into();
            }
        }
    }

    fn active_render(&self) -> Option<(&Active, Option<Batch>)> {
        let active = self.active.as_ref()?;
        let job = self.s.jobs.iter().rev().find(|j| j.id == active.id)?;
        matches!(job.task, Task::Generate(..)).then_some((active, job.batch))
    }

    fn interrupt_render(&mut self) {
        if let Some((active, batch)) = self.active_render() {
            active.cancel.store(true, Ordering::Relaxed);
            if let Some(batch) = batch {
                self.cancel_pending_batch(batch.id);
                self.save_state();
            }
            self.ctx.request_repaint();
        }
    }

    fn render_canvas(&mut self, ui: &mut Ui) -> bool {
        let Some((active, batch)) = self.active_render() else {
            return false;
        };
        let (step, total) = active.progress;
        let mut interrupt = false;
        ui.horizontal_wrapped(|ui| {
            interrupt = ui.add_enabled(!active.cancel.load(Ordering::Relaxed),
                Button::new(RichText::new(if batch.is_some() {"Interrupt batch"} else {"Interrupt"}).color(Color32::LIGHT_RED)))
                .on_hover_text("Stop this render and the remaining images in its batch. Completed images stay in History.")
                .clicked();
            if let Some(batch)=batch {
                ui.strong(format!("Image {} / {}",batch.number,batch.count));
            }
            if active.cancel.load(Ordering::Relaxed) {
                ui.label("Stopping…");
            } else if total > 0 && !active.saving {
                ui.label(format!("Step {step} / {total}"));
            } else {
                ui.label(render_phase(active));
            }
            if let Some(eta)=active.remaining {
                ui.weak(format!("~{} s left",eta.as_secs().max(1))).on_hover_text("Estimated time for this pass");
            }
        });
        if interrupt {
            self.interrupt_render();
        }
        if total > 0 {
            ui.add(
                ProgressBar::new(step as f32 / total as f32)
                    .desired_width(ui.available_width())
                    .desired_height(4.),
            );
        }
        if let Some(texture) = &self.step_texture {
            picture(ui, texture, ui.available_size())
                .on_hover_text("Early draft. Color and detail can change through the final step.");
            return true;
        }
        false
    }
    fn validate_render(&mut self, g: &Generation) -> Option<()> {
        if self.s.workers.renderer.as_os_str().is_empty() && !self.installing(false) {
            self.engine_options(false);
            self.error("Install or locate an image engine first.");
            return None;
        }
        if (g.model == self.s.gen_settings.model && self.missing(Slot::Model))
            || self.missing(Slot::Renderer)
        {
            self.error("Reconnect the missing drive or locate the files in Create.");
            return None;
        }
        if g.model.as_os_str().is_empty() {
            self.error("Add a file or folder under Base model, or open Discover.");
            return None;
        }
        if let Err(e) = g.validate() {
            self.error(e.to_string());
            return None;
        }
        let base = self
            .models
            .iter()
            .find(|m| m.path.as_ref() == Some(&g.model));
        let family = base.map_or("", |m| m.family.as_str());
        if g.character.is_some() && !self.reference_available(&g.model) {
            self.error("This model does not have a verified reference profile.");
            return None;
        }
        if g.character.is_some()
            && let Some(reason) = character::unavailable(g, family)
        {
            self.error(reason);
            return None;
        }
        if let Err(err) = g.effects.check_family(family) {
            self.error(err.to_string());
            return None;
        }
        if let Some(base) = base {
            if let Some((w, h)) = crate::presets::canvas_suggestion(g, &base.family)
                && self
                    .s
                    .workers
                    .renderer
                    .parent()
                    .and_then(|p| p.file_name())
                    .is_some_and(|name| {
                        name.to_string_lossy()
                            .starts_with(&format!("sd-{}-", generation::RELEASE))
                    })
            {
                self.error(format!(
                    "Use Fit · {w} × {h} under Canvas. This image engine needs 64 px increments."
                ));
                return None;
            }
            for l in g.loras.iter().filter(|l| l.weight != 0.) {
                if self
                    .models
                    .iter()
                    .find(|m| m.path.as_ref() == Some(&l.path))
                    .is_some_and(|m| self.needs_lora_review(m, base))
                {
                    self.ctx
                        .data_mut(|d| d.insert_temp(Id::new("review-stack"), true));
                    self.warn(format!(
                        "{} uses a different base. Choose Try anyway in the LoRA stack to run this pairing.",
                        filename(&l.path)
                    ));
                    return None;
                }
            }
        }
        Some(())
    }
    fn save_regions(&mut self, g: &mut Generation, regions: &[[f32; 4]]) -> Option<()> {
        if g.init.is_some() && !regions.is_empty() {
            if g.effects.regional {
                self.error("Clear manual masks before using regional prompts.");
                return None;
            }
            let file = self.root.join(format!(
                "mask-{}.png",
                stamp().max(self.s.jobs.last().map_or(1, |j| j.id.saturating_add(1)))
            ));
            let buf = match bop_not_slop::region_mask::region_mask(g.width, g.height, regions) {
                Ok(buf) => buf,
                Err(e) => {
                    self.error(e);
                    return None;
                }
            };
            let Some(img) = image::GrayImage::from_raw(g.width, g.height, buf) else {
                self.error("Mask size mismatch");
                return None;
            };
            if let Err(e) = img.save(&file) {
                self.error(format!("Could not save mask. {e}"));
                return None;
            }
            g.mask = Some(file);
        }
        Some(())
    }
    fn detect(&mut self) {
        if let (Some(det), Some(src)) = (self.s.detector.clone(), self.s.gen_settings.init.clone())
        {
            let exe = self.s.workers.renderer.clone();
            self.say("Finding regions on this device…");
            self.spawn(move || {
                let boxes =
                    generation::detect_targets(&exe, &det, &src, 0.3, "", &AtomicBool::new(false))?
                        .into_iter()
                        .map(|target| target.bounds)
                        .collect();
                Ok(Msg::Detected(src, boxes))
            });
        } else {
            self.error("Choose a source image and a detector from Setup.");
        }
    }
    pub fn create(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        let compact = ctx.screen_rect().width() < 1160.;
        panel_frame(
            ctx,
            true,
            if compact { 284. } else { 340. },
            "compose",
            |ui| {
                let needs_setup = self.missing(Slot::Renderer)
                    || (self.s.workers.renderer.as_os_str().is_empty()
                        && !self.installing(false)
                        && !generation::engines().is_empty());
                let footer = if needs_setup {
                    0.
                } else {
                    37. + ui.spacing().item_spacing.y
                };
                panel_scroll(ui, "compose", footer, |ui| {
                    if ui
                        .link("Open recipe")
                        .on_hover_text("Open a BNO recipe or a PNG with BNO or Forge settings.")
                        .clicked()
                    {
                        self.pick(Pick::LoadRecipe);
                    }
                    if self
                    .embedded
                    .as_ref()
                    .is_some_and(|(path, _)| self.s.gen_settings.init.as_ref() == Some(path))
                    && full(ui, "Restore PNG settings")
                        .on_hover_text(
                            "Apply the embedded settings. Use Undo restore in History to go back.",
                        )
                        .clicked()
                    && let Some((_, recipe)) = self.embedded.take()
                {
                    self.handle(Msg::ImageRecipe(None, recipe));
                }
                    ui.horizontal(|ui| {
                        self.readiness(ui);
                        section(ui, "Base model");
                        if let Some(base) = self.current_checkpoint() {
                            ui.small(&base.family).on_hover_text(
                                "Match this model family to the LoRAs you want to use.",
                            );
                        }
                    });
                    self.base_picker(ui);
                    let positive_id = ui.make_persistent_id("positive");
                    ui.horizontal(|ui|{
                        section(ui, "Prompt");
                        if ui.small_button("Variations").on_hover_text("Select words in your prompt to replace, or vary seed or LoRA strength. Ctrl+Shift+G").clicked() || self.variation_requested {
                            let selection=TextEdit::load_state(ctx,positive_id)
                                .and_then(|s|s.cursor.char_range()).map(|r|r.as_sorted_char_range());
                            self.start_variations(selection);
                        }
                    });
                    let g = &mut self.s.gen_settings;
                    models::prompt_field(
                        ui,
                        "positive",
                        &mut g.prompt,
                        4,
                        8,
                        "Describe the scene, light and details…",
                    );
                    models::prompt_field(
                        ui,
                        "negative",
                        &mut g.negative,
                        2,
                        5,
                        "Negative prompt · optional",
                    );
                    section(ui, "LoRA stack");
                    if ui
                        .ctx()
                        .data_mut(|d| d.remove_temp::<bool>(Id::new("review-stack")))
                        .unwrap_or(false)
                    {
                        ui.scroll_to_cursor(Some(Align::TOP));
                    }
                    let mut remove = None;
                    let mut uninstall = None;
                    let mut switch_base = None;
                    for (i, l) in g.loras.iter_mut().enumerate() {
                        ui.push_id(i, |ui| {
                        let m = self
                            .models
                            .iter()
                            .find(|m| m.path.as_ref() == Some(&l.path));
                        ui.horizontal(|ui| {
                            if Icon::Close.button(ui, "Remove from stack · keep file").clicked() {
                                remove = Some(i);
                            }
                            let name = m.map_or_else(|| filename(&l.path), |m| m.name.clone());
                            ui.label(short(&name, 22)).on_hover_text(format!("{name}\n{}",l.path.display()));
                            if let Some(adapter)=m && Icon::Trash.button(ui, "Uninstall LoRA").clicked() {
                                uninstall = Some(adapter.clone());
                            }
                            if l.weight == 0. {
                                ui.small("Off").on_hover_text("Change the strength to use this LoRA again.");
                            }
                        });
                        if let Some(adapter) = m
                            && let Some(base) = self.models.iter().find(|model| model.path.as_ref() == Some(&g.model)) {
                            let pair = format!("{} LoRA · {} base",adapter.family, base.family);
                            match models::fit(adapter, Some(base)) {
                                models::Fit::Match => (),
                                models::Fit::Related => {
                                    ui.small("May work · results can vary").on_hover_text(format!("{pair}. Strength and style may differ."));
                                }
                                models::Fit::Unclear => {
                                    ui.small("Compatibility unknown").on_hover_text(format!("{pair}. The file does not identify a supported model type."));
                                }
                                models::Fit::Mismatch => {
                                    ui.colored_label(Color32::from_rgb(255,196,107), pair)
                                        .on_hover_text("Different model families can use completely different layers. A mismatch may stop the render.");
                                    if let Some(selected) = models::alternative_base(ui,adapter,&self.models) {
                                        switch_base = Some(selected);
                                    }
                                    let allowed = self.lora_trials.get(&l.path) == Some(&g.model);
                                    if !allowed { hint(ui, "May fail to load or have no effect."); }
                                    if ui.small_button(if allowed { "Undo trial" } else { "Try anyway" })
                                        .on_hover_text("Applies to this pairing for this session, including Live Canvas.").clicked() {
                                        if allowed {self.lora_trials.remove(&l.path);} else {self.lora_trials.insert(l.path.clone(),g.model.clone());}
                                    }
                                }
                            }
                        }
                        ui.add(Slider::new(&mut l.weight, -1.0..=2.0).step_by(0.05));
                        if let Some(m) = m
                            && !m.triggers.is_empty()
                            && Icon::Add
                                .action(ui, "Insert trigger words")
                                .on_hover_text(m.triggers.join(", "))
                                .clicked()
                        {
                            if !g.prompt.is_empty() {
                                g.prompt.push_str(", ");
                            }
                            g.prompt.push_str(&m.triggers.join(", "));
                        }
                    });
                    }
                    if let Some(i) = remove {
                        self.lora_trials.remove(&g.loras.remove(i).path);
                    }
                    if let Some(index) = switch_base {
                        crate::presets::choose_checkpoint(g, &self.models[index], &self.models);
                    }
                    if let Some(adapter) = uninstall {
                        self.request_model_removal(&adapter);
                    }
                    self.lora_picker(ui);
                    self.character_picker(ui);
                    rule(ui);
                    let g = &mut self.s.gen_settings;
                    section(ui, "Canvas");
                    ui.horizontal_wrapped(|ui| {
                        for n in [512, 768, 1024] {
                            if pill(ui, &n.to_string(), g.width == n && g.height == n, col)
                                .clicked()
                            {
                                g.width = n;
                                g.height = n;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add(
                            DragValue::new(&mut g.width)
                                .speed(8)
                                .range(64..=4096)
                                .suffix(" px"),
                        );
                        ui.label("×");
                        ui.add(
                            DragValue::new(&mut g.height)
                                .speed(8)
                                .range(64..=4096)
                                .suffix(" px"),
                        );
                    });
                    let family = self
                        .models
                        .iter()
                        .find(|m| m.path.as_ref() == Some(&g.model))
                        .map_or("", |m| m.family.as_str());
                    if let Some((w,h))=crate::presets::canvas_suggestion(g,family)
                    && full(ui,&format!("Fit · {w} × {h}"))
                        .on_hover_text("Align each side to 64 px for this model. The original image stays unchanged.")
                        .clicked() {
                    (g.width,g.height)=(w,h);
                }
                    ui.horizontal_wrapped(|ui| {
                    ui.label("Seed").on_hover_text("The starting pattern. Keep this number to compare small changes to your prompt.");
                    ui.add(DragValue::new(&mut g.seed).speed(1));
                    if ui.button("Shuffle").on_hover_text("Pick a new seed for a different variation. Generate when ready.").clicked() {
                        g.seed = (stamp() as u32).wrapping_mul(2654435761);
                    }
                });
                    if self.missing(Slot::Renderer) {
                        ui.colored_label(Color32::LIGHT_RED, "Image engine unavailable");
                        if full(ui, "Locate engine").clicked() {
                            self.pick(Pick::Renderer);
                        }
                        ui.horizontal(|ui| {
                            if ui.link("Check again").clicked() {
                                self.recheck(Slot::Renderer);
                            }
                            if ui.link("Install an engine").clicked() {
                                self.engine_options(false);
                            }
                        });
                    } else if needs_setup {
                        if primary(ui, "Prepare image engine", col)
                        .on_hover_text("Download the image engine for this computer. Your models stay in place.").clicked() {
                        self.enqueue(Task::AutoRenderer);
                    }
                        if ui.link("Choose another engine").clicked() {
                            self.engine_options(false);
                        }
                    }
                    if let Some(a) = &self.active {
                        let (x, y) = a.progress;
                        if y > 0 && self.active_render().is_none() {
                            ui.add(ProgressBar::new(x as f32 / y as f32).show_percentage());
                        }
                        if ui.link("Working    /    Open queue").clicked() {
                            self.s.page = Page::Queue;
                        }
                    }
                });
                if !needs_setup {
                    let refine = self.s.gen_settings.init.is_some();
                    let label = match (refine, self.batch_count) {
                        (true, 1) => "Refine image".to_owned(),
                        (false, 1) => "Generate".to_owned(),
                        (true, n) => format!("Refine · {n} images"),
                        (false, n) => format!("Generate · {n} images"),
                    };
                    if primary(ui, &label, col)
                        .on_hover_text(
                            "Ctrl+Enter · Add this image to Queue. You can keep working while it renders.",
                        )
                        .clicked()
                    {
                        self.submit();
                    }
                }
            },
        );
        show_panel(
            ctx,
            false,
            if compact { 252. } else { 292. },
            "controls",
            |ui| {
                let mut pick = None;
                let memory = memory::Memory::from_studio(self);
                let g = &mut self.s.gen_settings;
                section(ui, "Sampling");
                let family = self
                    .models
                    .iter()
                    .find(|m| m.path.as_ref() == Some(&g.model))
                    .map_or("", |m| m.family.as_str());
                let supported = crate::presets::supports(g, family);
                ui.horizontal_wrapped(|ui| {
                    use crate::presets::Preset;
                    ui.spacing_mut().item_spacing.x = 4.;
                    for (preset, help) in [
                        (
                            Preset::Draft,
                            "Try fewer sampling steps with the selected checkpoint.",
                        ),
                        (
                            Preset::Balanced,
                            "Apply a balanced sampling recipe for this model family.",
                        ),
                        (
                            Preset::Studio,
                            "Favor detail. Disable approximate denoising caches.",
                        ),
                    ] {
                        if ui
                            .add_enabled(supported, Button::new(format!("{preset:?}")).small())
                            .on_hover_text(help)
                            .on_disabled_hover_text(
                                "Choose a recognized SD, SDXL or SDXS text-to-image checkpoint.",
                            )
                            .clicked()
                        {
                            preset.apply(g, family);
                        }
                    }
                });
                ui.scope(|ui| {
                    // Reserve the label width even on compact, resizable panels.
                    ui.spacing_mut().slider_width=(ui.available_width()-148.).clamp(64., 135.);
                    ui.add(Slider::new(&mut g.steps, 1..=250).logarithmic(true).text("Steps"))
                        .on_hover_text("Sampling steps per image. Fewer steps are faster. Click the number to type an exact value.");
                    ui.add(Slider::new(&mut self.batch_count, 1..=100).logarithmic(true).text("Batch count"))
                        .on_hover_text("Render one image at a time. Start with your seed, then add one for each image. Restarts at 1 when BNO opens.");
                });
                let mut previews = !self.s.hide_step_previews;
                if ui.checkbox(&mut previews, "Step previews")
                    .on_hover_text("Show the current image as it renders. Applies to the next image. Drafts stay out of History.")
                    .changed() { self.s.hide_step_previews = !previews; }
                let detector_download = adetailer::show(
                    ui,
                    g,
                    family,
                    adetailer::Sources {
                        models: &self.models,
                        detector: self.s.detector.as_deref(),
                        jobs: &self.s.jobs,
                    },
                    &mut self.s.detector_folders,
                    &mut pick,
                );
                if ui
                    .toggle_value(&mut self.s.advanced_sampling, "Advanced sampling")
                    .on_hover_text("Guidance, sampler and scheduler")
                    .changed()
                {
                    self.ctx.request_repaint();
                }
                if self.s.advanced_sampling {
                    ui.add(Slider::new(&mut g.cfg, 0.0..=20.).text("CFG").step_by(0.1));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("SDXL").clicked() {
                            g.width = 1024;
                            g.height = 1024;
                            g.steps = 24;
                            g.cfg = 6.;
                            g.sampler = "auto".into();
                            g.scheduler = "auto".into();
                        }
                        if ui
                            .button("SDXS")
                            .on_hover_text("One step, only for SDXS weights")
                            .clicked()
                        {
                            draft(g);
                        }
                    });
                    hint(ui, "Sampler");
                    combo(ui, "sampler", &mut g.sampler, generation::SAMPLERS);
                    hint(ui, "Scheduler");
                    combo(ui, "schedule", &mut g.scheduler, generation::SCHEDULERS);
                }
                rule(ui);
                section(ui, "Refine");
                let before = g.init.clone();
                if optional_file(ui, "Source image", &mut g.init) {
                    pick = Some(Pick::Init);
                }
                if before.is_some() && g.init.is_none() {
                    self.boxes.clear();
                    g.mask = None;
                    g.effects.skip_img2img = false;
                    self.show_source = false;
                }
                let mut detect = false;
                if g.init.is_some() {
                    ui.add(Slider::new(&mut g.strength, 0.01..=1.).text("Strength"));
                    ui.checkbox(&mut self.show_source, "Edit source regions");
                    if optional_file(ui, "Mask", &mut g.mask) {
                        pick = Some(Pick::Mask);
                    }
                    if optional_file(ui, "Detector", &mut self.s.detector) {
                        pick = Some(Pick::Detector);
                    }
                    if full(ui, "Find detail regions").clicked() {
                        detect = true;
                    }
                    hint(
                        ui,
                        "Drag rectangles on the source. White mask areas are redrawn.",
                    );
                    if !self.boxes.is_empty() {
                        if ui
                            .button(format!("Undo region   ·   {}", self.boxes.len()))
                            .clicked()
                        {
                            self.boxes.pop();
                        }
                        if ui.small_button("Clear all").clicked() {
                            self.boxes.clear();
                        }
                    }
                }
                let acquire = effects::tools(ui, g, family, &self.s.jobs, &mut pick);
                rule(ui);
                section(ui, "Performance");
                memory.generation(ui, g);
                hint(ui, "Denoising cache");
                combo(ui, "cache", &mut g.cache, generation::CACHES);
                if g.cache != "off" {
                    hint(
                        ui,
                        "Approximate caching may change details. Use ucache for UNet and easycache for DiT.",
                    );
                }
                CollapsingHeader::new("Device & threads")
                    .icon(icons::disclosure)
                    .show(ui, |ui| {
                        combo(ui, "backend", &mut g.backend, generation::BACKENDS);
                        ui.add(
                            DragValue::new(&mut g.threads)
                                .range(0..=512)
                                .suffix(" CPU threads"),
                        );
                        hint(ui, "0 uses engine defaults.");
                    });
                CollapsingHeader::new("Separate weights")
                    .icon(icons::disclosure)
                    .show(ui, |ui| {
                        ui.checkbox(&mut g.split_model, "Diffusion only base");
                        for (label, slot, which) in [
                            ("VAE", &mut g.vae, Pick::Vae),
                            ("CLIP L", &mut g.clip_l, Pick::ClipL),
                            ("CLIP G", &mut g.clip_g, Pick::ClipG),
                            ("T5 XXL", &mut g.t5xxl, Pick::T5),
                            ("LLM", &mut g.llm, Pick::Llm),
                        ] {
                            if optional_file(ui, label, slot) {
                                pick = Some(which);
                            }
                        }
                    });
                self.refresh_detectors();
                if let Some((name, index, slot)) = detector_download {
                    self.enqueue_detail(name, index, slot);
                }
                if let Some(name) = acquire {
                    self.enqueue(Task::Weight(name));
                }
                if detect {
                    self.detect();
                }
                if let Some(p) = pick {
                    self.pick(p);
                }
            },
        );
        CentralPanel::default()
            .frame(Frame::new().inner_margin(14))
            .show(ctx, |ui| {
                if self.render_canvas(ui) || self.live_canvas(ui) {
                    return;
                }
                if !self.show_source
                    && let Some(id) = self.s.viewing
                    && let Some(job) = self.s.jobs.iter().rev().find(|j| j.id == id)
                    && let Task::Generate(saved, _) = &job.task
                    && (**saved != self.s.gen_settings || !self.boxes.is_empty())
                {
                    let saved = saved.clone();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Changes pending").color(col))
                            .on_hover_text("The image shown was made with different settings.");
                        if ui.small_button("Restore image settings").clicked() {
                            self.s.snapshot = Some(self.s.gen_settings.clone());
                            self.s.gen_settings = *saved;
                            self.s.parent = Some(id);
                            self.boxes.clear();
                            self.mark_changed();
                        }
                    });
                }
                let path = if self.show_source {
                    self.s.gen_settings.init.clone()
                } else {
                    self.out(self.s.viewing)
                };
                if let Some(path) = path {
                    if let Some(t) = self.texture(Some(&path), None, 1600) {
                        let resp = picture(
                            ui,
                            &t,
                            vec2(ui.available_width(), (ui.available_height() - 63.).max(20.)),
                        );
                        if self.show_source {
                            let r = resp.rect;
                            let to_unit = |p: Pos2| {
                                ((p - r.min) / r.size()).clamp(Vec2::ZERO, Vec2::splat(1.))
                            };
                            if resp.drag_started() {
                                self.start_box = ctx.input(|i| i.pointer.press_origin());
                            }
                            if let (Some(a), Some(b)) =
                                (self.start_box, ctx.input(|i| i.pointer.interact_pos()))
                            {
                                let p = to_unit(a);
                                let q = to_unit(b);
                                ui.painter().rect_stroke(
                                    Rect::from_two_pos(a, b).intersect(r),
                                    3,
                                    Stroke::new(1., col),
                                    StrokeKind::Inside,
                                );
                                if resp.drag_stopped() {
                                    if (p.x - q.x).abs() > 0.005 && (p.y - q.y).abs() > 0.005 {
                                        self.boxes.push([
                                            p.x.min(q.x),
                                            p.y.min(q.y),
                                            p.x.max(q.x),
                                            p.y.max(q.y),
                                        ]);
                                        self.s.gen_settings.mask = None;
                                    }
                                    self.start_box = None;
                                }
                            }
                            for b in &self.boxes {
                                let region = Rect::from_min_max(
                                    r.min + r.size() * vec2(b[0], b[1]),
                                    r.min + r.size() * vec2(b[2], b[3]),
                                );
                                ui.painter().rect(
                                    region,
                                    4,
                                    col.gamma_multiply(0.2),
                                    Stroke::new(1., col),
                                    StrokeKind::Inside,
                                );
                            }
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        if !self.show_source && ui.button("Refine this").clicked() {
                            self.selected(Pick::Init, path.clone());
                        }
                        if !self.show_source {
                            self.export_menu(ui, &path, false);
                        }
                        if ui.button("History").clicked() {
                            self.s.page = Page::History;
                        }
                    });
                } else {
                    let r = ui.available_rect_before_wrap();
                    self.sky.orbit(
                        ui,
                        r.center() - vec2(0., 65.),
                        50.,
                        col,
                        self.s.view.reduced,
                    );
                    ui.painter().text(
                        r.center() + vec2(0., 18.),
                        Align2::CENTER_CENTER,
                        "Your canvas",
                        strong(25.),
                        TEXT,
                    );
                    let msg = if self.active.is_some() {
                        "Job in progress"
                    } else if self.s.workers.renderer.as_os_str().is_empty() {
                        if self.installing(false) {
                            "Preparing the image engine…"
                        } else {
                            "Prepare an image engine to begin"
                        }
                    } else if self.s.gen_settings.model.as_os_str().is_empty() {
                        "Add a base model to begin"
                    } else {
                        "Describe an image to begin"
                    };
                    ui.painter().text(
                        r.center() + vec2(0., 52.),
                        Align2::CENTER_CENTER,
                        msg,
                        FontId::proportional(14.),
                        MUTED,
                    );
                }
            });
    }
}
fn draft(g: &mut Generation) {
    g.sdxs_defaults();
}
impl Studio {
    pub fn history(&mut self, ctx: &Context) {
        let c = accent(self.s.view.theme);
        let ids: Vec<_> = self
            .s
            .jobs
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(i, j)| {
                (j.status == Status::Done && matches!(j.task, Task::Generate(..))).then_some(i)
            })
            .collect();
        if let Some(id) = self.history_selection
            && let Some(n) = ids.iter().position(|&i| self.s.jobs[i].id == id)
        {
            self.history = n;
        }
        let filtered: Vec<_> = ids
            .iter()
            .enumerate()
            .filter(|&(_, &i)| {
                !self.starred_only || self.s.starred_images.contains(&self.s.jobs[i].id)
            })
            .collect();
        if self.starred_only && !filtered.iter().any(|(n, _)| *n == self.history) {
            self.history = filtered.first().map_or(usize::MAX, |(n, _)| *n);
        }
        if !self.starred_only && self.history >= ids.len() {
            self.history = 0;
        }
        panel_frame(ctx, true, 292., "runs", |ui| {
            ui.horizontal(|ui| {
                section(ui, "Saved images");
                ui.toggle_value(&mut self.starred_only, "Favorites");
            });
            if filtered.is_empty() {
                hint(
                    ui,
                    if self.starred_only {
                        "No favorites yet."
                    } else {
                        "Your completed images will appear here."
                    },
                );
            }
            ScrollArea::vertical().id_salt("thumbs").show_rows(
                ui,
                72.,
                filtered.len(),
                |ui, rows| {
                    for row in rows {
                        let (n, &i) = filtered[row];
                        let j = &self.s.jobs[i];
                        let Task::Generate(g, _) = &j.task else {
                            continue;
                        };
                        let (id, path) = (j.id, j.output.clone());
                        let (rect, r) =
                            ui.allocate_exact_size(vec2(ui.available_width(), 72.), Sense::click());
                        let selected = n == self.history;
                        let paint = ui.painter().with_clip_rect(ui.clip_rect().intersect(rect));
                        paint.rect_filled(
                            rect,
                            8,
                            if selected {
                                c.gamma_multiply(0.17)
                            } else if r.hovered() {
                                LINE
                            } else {
                                PANEL
                            },
                        );
                        let label = if let Some(b) = j.batch {
                            format!("Batch · {} / {}", b.number, b.count)
                        } else if let Some(group) = j.variation_group {
                            let first = ids
                                .iter()
                                .position(|&i| self.s.jobs[i].id == group)
                                .map_or(ids.len() - n, |i| ids.len() - i);
                            format!("Set {first}  ·  {}", ids.len() - n)
                        } else {
                            format!("Image {}", ids.len() - n)
                        };
                        let left = rect.left_top() + vec2(77., 16.);
                        paint.text(
                            left,
                            Align2::LEFT_CENTER,
                            label,
                            strong(13.),
                            if selected { c } else { TEXT },
                        );
                        if self.s.starred_images.contains(&id) {
                            Icon::Favorite.paint(
                                &paint,
                                rect.right_top() + vec2(-16., 16.),
                                14.,
                                c,
                            );
                        }
                        paint.text(
                            left + vec2(0., 21.),
                            Align2::LEFT_CENTER,
                            short(&g.prompt, 22),
                            FontId::proportional(12.),
                            TEXT,
                        );
                        paint.text(
                            left + vec2(0., 39.),
                            Align2::LEFT_CENTER,
                            format!("{} × {}   ·   {}", g.width, g.height, g.seed),
                            FontId::proportional(11.),
                            MUTED,
                        );
                        if r.on_hover_cursor(CursorIcon::PointingHand)
                            .on_hover_text(format!(
                                "{}\n{} · {} steps · CFG {} · {} LoRAs",
                                g.prompt,
                                filename(&g.model),
                                g.steps,
                                g.cfg,
                                g.loras.len()
                            ))
                            .clicked()
                        {
                            self.history = n;
                        }
                        if let Some(path) = path
                            && let Some(t) = self.texture(Some(&path), None, 128)
                        {
                            let sz = t.size_vec2();
                            let dest = Rect::from_center_size(
                                rect.left_center() + vec2(36., 0.),
                                sz * (62. / sz.max_elem()),
                            );
                            paint.image(
                                t.id(),
                                dest,
                                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                                Color32::WHITE,
                            );
                        }
                    }
                },
            );
        });
        self.history_selection = ids.get(self.history).map(|&i| self.s.jobs[i].id);
        let Some(&index) = ids.get(self.history) else {
            CentralPanel::default().show(ctx, |ui| {
                ui.add_space(32.);
                title(ui, "History");
                if ui.button("Create an image").clicked() {
                    self.s.page = Page::Create;
                }
            });
            return;
        };
        let job = self.s.jobs[index].clone();
        let Task::Generate(g, parent) = job.task else {
            return;
        };
        let image_number = |id| {
            ids.iter()
                .position(|&i| self.s.jobs[i].id == id)
                .map(|n| ids.len() - n)
        };
        let source_number = parent.and_then(image_number);
        let pinned = self.s.compare.and_then(image_number);
        let current_number = ids.len() - self.history;
        let before_id = Id::new(("before-detail", job.id));
        let mut show_before = ctx.data(|d| d.get_temp::<bool>(before_id).unwrap_or(false));
        let original = job
            .output
            .as_ref()
            .map(|p| p.with_extension("original.png"));
        show_panel(ctx, false, 292., "recipe", |ui| {
            ui.horizontal(|ui| {
                section(ui, "Recipe");
                let starred = self.s.starred_images.contains(&job.id);
                if Icon::Favorite.pill(ui, "Favorite", starred, c).clicked() {
                    if !self.s.starred_images.remove(&job.id) {
                        self.s.starred_images.insert(job.id);
                    }
                    self.mark_changed();
                }
            });
            title(ui, &filename(&g.model));
            ui.label(&g.prompt);
            row(ui, "Canvas", &format!("{} × {}", g.width, g.height));
            if g.effects.hires || g.effects.upscale {
                let (w, h) = g.effects.output_size(&g);
                row(ui, "Output", &format!("{w} × {h}"));
            }
            if g.effects.control {
                row(ui, "ControlNet", &g.effects.control_type);
            }
            if g.effects.hires {
                row(
                    ui,
                    "Second pass",
                    &format!("{} steps", g.effects.second_steps),
                );
            }
            if g.effects.upscale {
                row(ui, "Upscale", &g.effects.upscaler);
            }
            if g.effects.detail {
                for (i, pass) in g.effects.passes.iter().enumerate() {
                    if pass.enabled
                        && let Some(path) = pass.detector.as_deref()
                    {
                        row(ui, &format!("ADetailer · {}", i + 1), &filename(path));
                    }
                }
            }
            row(ui, "Seed", &g.seed.to_string());
            if let Some(c) = &g.character
                && self.reference_available(&g.model)
            {
                row(ui, "Character", &filename(&c.profile));
            }
            row(ui, "Steps", &g.steps.to_string());
            row(ui, "CFG", &g.cfg.to_string());
            row(ui, "Sampler", &g.sampler);
            row(ui, "Time", &format!("{:.2} s", job.millis as f64 / 1000.));
            if let Some(n) = source_number
                && ui
                    .link(format!("From image {n}"))
                    .on_hover_text("View the image you started from")
                    .clicked()
            {
                self.history = ids.len() - n;
                self.history_selection = parent;
                self.starred_only = false;
            }
            for l in &g.loras {
                row(ui, &short(&filename(&l.path), 16), &l.weight.to_string());
            }
            rule(ui);
            if primary(ui, "Open as new branch", c)
                .on_hover_text("Copy these settings to Create. The saved image stays in History.")
                .clicked()
            {
                self.s.snapshot = Some(self.s.gen_settings.clone());
                self.s.gen_settings = (*g).clone();
                self.boxes.clear();
                self.s.parent = Some(job.id);
                self.s.viewing = Some(job.id);
                self.s.page = Page::Create;
                self.show_source = false;
            }
            if full(ui, "Restore prompts only").clicked() {
                self.s.snapshot = Some(self.s.gen_settings.clone());
                self.s.gen_settings.prompt = g.prompt.clone();
                self.s.gen_settings.negative = g.negative.clone();
                self.say("Prompts restored in Create");
            }
            if full(ui, "Restore model stack").clicked() {
                self.s.snapshot = Some(self.s.gen_settings.clone());
                let t = &mut self.s.gen_settings;
                t.model = g.model.clone();
                t.loras = g.loras.clone();
                t.character.clone_from(&g.character);
                t.vae = g.vae.clone();
                t.clip_l = g.clip_l.clone();
                t.clip_g = g.clip_g.clone();
                t.t5xxl = g.t5xxl.clone();
                t.llm = g.llm.clone();
                t.split_model = g.split_model;
                self.say("Model stack restored in Create");
            }
            if self.s.snapshot.is_some() && full(ui, "Undo restore").clicked() {
                self.s.gen_settings = self.s.snapshot.take().unwrap();
                self.say("Restored previous settings");
            }
            if (g.effects.detail || g.effects.upscale || g.effects.regional)
                && full(
                    ui,
                    if show_before {
                        "Hide original"
                    } else {
                        "Compare with original"
                    },
                )
                .clicked()
            {
                if show_before || original.as_ref().is_some_and(|p| p.is_file()) {
                    show_before = !show_before;
                    ctx.data_mut(|d| d.insert_temp(before_id, show_before));
                } else {
                    self.say("No separate original. Auto detail keeps the first image when nothing is detected.");
                }
            }
            if full(ui, "Compare with this image").clicked() {
                show_before = false;
                ctx.data_mut(|d| d.insert_temp(before_id, false));
                self.s.compare = Some(job.id);
            }
            if self.s.compare.is_some() && ui.button("Clear comparison").clicked() {
                self.s.compare = None;
            }
            if full(ui,"Export recipe").on_hover_text("Includes prompts, seed, sampling settings and model filenames. Excludes private paths, source images and keys.").clicked(){
                match bop_not_slop::recipe::Recipe::from_run(&g,&self.models).and_then(|r|Ok(serde_json::to_vec_pretty(&r)?)){
                    Ok(body)=>self.pick(Pick::SaveRecipe(body)),Err(e)=>self.error(e.to_string())
                }
            }
            if let Some(path) = &job.output {
                self.export_menu(ui, path, true);
                if let Some(dir) = path.parent()
                    && full(ui, "Show folder").clicked()
                {
                    self.open(dir.to_owned());
                }
            }
            if let Some(path) = &job.output
                && full(ui,"PNG with settings").on_hover_text("Includes prompts and model filenames in the image. Use Export image to keep settings private.").clicked()
            {
                match bop_not_slop::recipe::Recipe::from_run(&g,&self.models){
                    Ok(recipe)=>self.pick(Pick::TaggedPng(path.clone(),Box::new(recipe))),Err(e)=>self.error(e.to_string())
                }
            }
        });
        CentralPanel::default()
            .frame(Frame::new().inner_margin(14))
            .show(ctx, |ui| {
                let mut paths: Vec<_> = job.output.into_iter().collect();
                if show_before && let Some(first) = original {
                    paths.insert(0, first);
                } else if let Some(other) = self.out(self.s.compare)
                    && self.s.compare != Some(job.id)
                {
                    paths.push(other);
                }
                if paths.len() == 2 {
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut self.s.wipe_compare, false, "Side by side");
                        ui.selectable_value(&mut self.s.wipe_compare, true, "Slider");
                        if self.s.wipe_compare {
                            hint(
                                ui,
                                if show_before {
                                    "Original  /  Result"
                                } else {
                                    "Selected  /  Pinned"
                                },
                            );
                        }
                    });
                    if self.s.wipe_compare {
                        let left = self.texture(Some(&paths[0]), None, 1600);
                        let right = self.texture(Some(&paths[1]), None, 1600);
                        if let (Some(a), Some(b)) = (left, right) {
                            let (area, response) = ui
                                .allocate_exact_size(ui.available_size(), Sense::click_and_drag());
                            let response = response.on_hover_cursor(CursorIcon::ResizeHorizontal);
                            if let Some(pos) = response.interact_pointer_pos() {
                                self.compare_at =
                                    ((pos.x - area.left()) / area.width().max(1.)).clamp(0., 1.);
                            }
                            let x = area.left() + area.width() * self.compare_at;
                            for (texture, clip) in [
                                (&a, Rect::from_min_max(area.min, pos2(x, area.bottom()))),
                                (&b, Rect::from_min_max(pos2(x, area.top()), area.max)),
                            ] {
                                let size = texture.size_vec2();
                                let dest = Rect::from_center_size(
                                    area.center(),
                                    size * (area.size() / size).min_elem(),
                                );
                                ui.painter().with_clip_rect(clip).image(
                                    texture.id(),
                                    dest,
                                    Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                                    Color32::WHITE,
                                );
                            }
                            ui.painter().vline(x, area.y_range(), Stroke::new(2., c));
                            ui.painter().circle_filled(pos2(x, area.center().y), 6., c);
                        }
                        return;
                    }
                }
                ui.columns(paths.len().max(1), |cols| {
                    for (i, path) in paths.iter().enumerate() {
                        let ui = &mut cols[i];
                        if paths.len() == 2 {
                            let caption = match (show_before, i) {
                                (true, 0) => "Original".to_owned(),
                                (false, 1) => pinned.map_or_else(
                                    || "Comparison".to_owned(),
                                    |n| format!("Comparing  ·  {n}"),
                                ),
                                _ => format!("Selected  ·  {current_number}"),
                            };
                            ui.colored_label(
                                if i == usize::from(show_before) {
                                    c
                                } else {
                                    MUTED
                                },
                                caption,
                            );
                        }
                        if let Some(t) = self.texture(Some(path), None, 1600) {
                            picture(ui, &t, ui.available_size());
                        }
                    }
                });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, path::Path, time::Instant};

    fn panel(
        ctx: &Context,
        click: Option<Pos2>,
        mut draw: impl FnMut(&mut Ui),
    ) -> HashMap<String, Pos2> {
        screen(ctx, vec2(300., 480.), click, |ctx| {
            CentralPanel::default().show(ctx, |ui| draw(ui));
        })
    }

    fn screen(
        ctx: &Context,
        size: Vec2,
        click: Option<Pos2>,
        draw: impl FnMut(&Context),
    ) -> HashMap<String, Pos2> {
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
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
        let out = ctx.run(input, draw);
        out.shapes
            .into_iter()
            .filter_map(|shape| match shape.shape {
                // Wrapped links share a text origin. Click the ink, excluding indentation.
                Shape::Text(t) => Some((
                    t.galley.text().to_owned(),
                    t.pos + t.galley.mesh_bounds.center().to_vec2(),
                )),
                _ => None,
            })
            .collect::<HashMap<_, _>>()
    }

    #[test]
    fn switch_from_anima_to_xl_and_open_detailer_and_uninstall() -> anyhow::Result<()> {
        use bop_not_slop::catalog::{Kind, Model};
        let tmp = tempfile::tempdir()?;
        let ctx = Context::default();
        ctx.style_mut(|style| style.animation_time = 0.);
        let mut app = Studio::new(&ctx, tmp.path().into(), Instant::now())?;
        for (kind, name, family) in [
            (Kind::Checkpoint, "Rain AM", "Anima"),
            (Kind::Checkpoint, "Rain XL", "Illustrious"),
            (Kind::Lora, "Watercolor", "SDXL 1.0"),
        ] {
            let mut m = Model::default();
            m.kind = kind;
            m.name = name.into();
            m.family = family.into();
            m.path = Some(tmp.path().join(format!("{name}.safetensors")));
            app.models.push(m);
        }
        app.use_model(&app.models[0].clone());
        app.use_model(&app.models[2].clone());
        let stack = app.s.gen_settings.loras.clone();
        let draw =
            |app: &mut Studio, click| screen(&ctx, vec2(1360., 850.), click, |ctx| app.create(ctx));
        let click = |app: &mut Studio, label: &str| {
            draw(app, None);
            let items = draw(app, None);
            let pos = items
                .iter()
                .find(|(k, _)| k.starts_with(label))
                .unwrap_or_else(|| panic!("Missing {label}: {:?}", items.keys()))
                .1;
            draw(app, Some(*pos));
        };
        click(&mut app, "Switch base");
        click(&mut app, "Rain XL");
        assert_eq!(app.current_checkpoint().unwrap().name, "Rain XL");
        assert_eq!(app.s.gen_settings.loras, stack);
        assert!(app.lora_trials.is_empty());
        click(&mut app, "ADetailer");
        click(&mut app, "Enable ADetailer");
        assert!(app.s.gen_settings.effects.detail);
        click(&mut app, "Get Face");
        assert!(matches!(&app.s.jobs[0].task,Task::Weight(name) if name.starts_with("Face")));
        assert_eq!(
            app.s.jobs[0].detail_target,
            Some((0, generation::DetailSlot::Detector))
        );
        app.s.jobs[0].status = Status::Failed;
        app.retry_job(app.s.jobs[0].id, Retry::Exact, false);
        assert_eq!(app.s.jobs[1].detail_target, app.s.jobs[0].detail_target);
        app.s.jobs.clear();
        app.s.setup_attempted = true;
        app.s.trainer_v2_checked = true;
        app.s.welcome_seen = true;
        app.s.updates.automatic = false;
        click(&mut app, "Uninstall");
        let mut dialog = || screen(&ctx, vec2(1360., 850.), None, |ctx| app.draw(ctx));
        dialog();
        let labels = dialog();
        assert!(
            labels.contains_key("Uninstall model?"),
            "{:?}",
            labels.keys()
        );
        assert_eq!(app.current_checkpoint().unwrap().name, "Rain XL");
        Ok(())
    }

    #[test]
    fn adetailer_tabs_route_files_and_keep_settings_separate() {
        use generation::DetailSlot;
        let ctx = Context::default();
        crate::ui::setup(&ctx);
        ctx.style_mut(|style| style.animation_time = 0.);
        let mut g = Generation {
            init: Some("source.png".into()),
            ..Default::default()
        };
        let draw = |g: &mut Generation, click| {
            let mut pick = None;
            let mut download = None;
            let labels = screen(&ctx, vec2(211., 4200.), click, |ctx| {
                CentralPanel::default().show(ctx, |ui| {
                    download = adetailer::show(
                        ui,
                        g,
                        "SDXL",
                        Default::default(),
                        &mut Default::default(),
                        &mut pick,
                    );
                });
            });
            (labels, pick, download)
        };
        let click = |g: &mut Generation, label: &str| {
            draw(g, None);
            let (labels, _, _) = draw(g, None);
            let pos = labels
                .get(label)
                .or_else(|| {
                    labels
                        .iter()
                        .find_map(|(k, p)| k.starts_with(label).then_some(p))
                })
                .unwrap_or_else(|| panic!("Missing {label} in {:?}", labels.keys()));
            draw(g, Some(*pos))
        };
        click(&mut g, "ADetailer");
        click(&mut g, "Enable ADetailer");
        click(&mut g, "Skip img2img");
        assert!(g.effects.skip_img2img);
        assert!(!draw(&mut g, None).0.contains_key("High resolution"));
        click(&mut g, "2");
        click(&mut g, "Enable pass 2");
        assert!(
            matches!(click(&mut g, "Get Hand").2, Some((name, 1, DetailSlot::Detector)) if name.starts_with("Hand"))
        );
        g.effects
            .select_detail_file(1, DetailSlot::Detector, "hand_yolov8n.safetensors".into());
        for label in [
            "Detection",
            "High resolution",
            "Mask preprocessing",
            "Inpaint parameters",
            "Separate resolution",
            "Separate steps",
            "Separate CFG scale",
            "Separate sampler",
            "Noise multiplier",
            "Separate checkpoint",
            "Separate VAE",
            "Separate modules",
            "Restore faces",
            "ControlNet",
            "All passes",
            "Reuse seed",
            "Save before ADetailer",
            "Save mask previews",
        ] {
            click(&mut g, label);
        }
        assert_eq!(
            g.effects.passes[0],
            generation::DetailPass {
                enabled: true,
                ..Default::default()
            }
        );
        let pass = &g.effects.passes[1];
        assert!(pass.enabled && pass.hd && pass.use_size && pass.use_steps && pass.use_cfg);
        assert!(
            pass.use_sampler
                && pass.use_noise
                && pass.use_checkpoint
                && pass.use_vae
                && pass.use_modules
        );
        assert!(pass.restore_face && pass.restore_detector.is_none());
        assert!(g.effects.same_seed && g.effects.save_before && g.effects.save_masks);
        assert!(matches!(
            click(&mut g, "Get Face").2,
            Some((_, 1, DetailSlot::RestoreDetector))
        ));
        assert!(matches!(
            click(&mut g, "CLIP G").1,
            Some(Pick::DetailFile(1, DetailSlot::ClipG))
        ));
        assert!(matches!(
            click(&mut g, "Output folder").1,
            Some(Pick::DetailFile(1, DetailSlot::Directory))
        ));
        assert!(matches!(
            click(&mut g, "Add detector folder").1,
            Some(Pick::DetectorFolder)
        ));
        g.effects.passes[1].control = "Custom".into();
        assert!(matches!(
            click(&mut g, "Guide image").1,
            Some(Pick::DetailFile(1, DetailSlot::Guide))
        ));
        g.effects
            .select_detail_file(1, DetailSlot::Detector, "yolov8n-seg.onnx".into());
        click(&mut g, "High resolution");
        assert!(!g.effects.passes[1].hd);
        let (labels, _, _) = draw(&mut g, None);
        for label in [
            "X offset",
            "Merge masks",
            "Same sampler",
            "Same scheduler",
            "None",
        ] {
            assert!(
                labels.contains_key(label),
                "{label} missing from {:?}",
                labels.keys()
            );
        }
    }

    #[test]
    fn create_batch_keeps_inputs_and_interrupts_only_that_batch() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, tmp.path().into(), Instant::now())?;
        app.s.workers.renderer = "sd-cli".into();
        app.s.gen_settings = Generation {
            model: "example.safetensors".into(),
            prompt: "a watercolor landscape".into(),
            seed: u32::MAX,
            steps: 13,
            ..Default::default()
        };
        app.batch_count = 3;
        app.submit();
        assert_eq!(app.s.jobs.len(), 3, "{}", app.note);
        let id = app.s.jobs[0].id;
        for (i, job) in app.s.jobs.iter().enumerate() {
            let Task::Generate(g, _) = &job.task else {
                panic!()
            };
            assert_eq!(
                job.batch,
                Some(Batch {
                    id,
                    number: i as u32 + 1,
                    count: 3
                })
            );
            assert_eq!(g.seed, [u32::MAX, 0, 1][i]);
            assert_eq!(g.steps, 13);
        }
        assert_eq!(app.s.gen_settings.seed, u32::MAX);
        app.batch_count = 1;
        app.submit();
        app.s.jobs[0].status = Status::Done;
        app.s.jobs[1].status = Status::Running;
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        app.active = Some(Active {
            id: app.s.jobs[1].id,
            rx: std::sync::mpsc::channel().1,
            cancel: cancel.clone(),
            progress: (4, 13),
            remaining: None,
            saving: false,
            copying_base: false,
            start: Instant::now(),
            previews: None,
        });
        let draw =
            |app: &mut Studio, click| screen(&ctx, vec2(960., 640.), click, |ctx| app.create(ctx));
        draw(&mut app, None);
        let items = draw(&mut app, None);
        for label in [
            "Step 4 / 13",
            "Steps",
            "Batch count",
            "Step previews",
            "ADetailer",
            "Interrupt batch",
        ] {
            assert!(
                items.contains_key(label),
                "missing {label}: {:?}",
                items.keys()
            );
        }
        draw(&mut app, Some(items["Interrupt batch"]));
        assert!(cancel.load(Ordering::Relaxed));
        assert_eq!(app.s.jobs[0].status, Status::Done);
        assert_eq!(app.s.jobs[2].status, Status::Cancelled);
        assert_eq!(app.s.jobs[3].status, Status::Waiting);
        Ok(())
    }

    #[test]
    fn queue_can_retry_legacy_failure_without_one_or_all_loras() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, tmp.path().into(), Instant::now())?;
        let g = Generation {
            model: "base.safetensors".into(),
            prompt: "a blue teapot".into(),
            seed: 239,
            loras: vec![
                generation::Lora {
                    path: "ink.safetensors".into(),
                    weight: 0.8,
                },
                generation::Lora {
                    path: "paper.safetensors".into(),
                    weight: 0.6,
                },
            ],
            ..Default::default()
        };
        let mut job = Job::new(Task::Generate(Box::new(g.clone()), Some(42)), &[]);
        job.variation_group = Some(9);
        job.status = Status::Failed;
        job.note = "Engine stopped (exit code: 1). [E] generate failed: line 42, column 15: LoRA '/tmp/adapter-0.safetensors' has no matching model weights --- main.cpp:841".into();
        app.s.jobs.push(job);
        recover(&mut app.s.jobs);
        app.cache_ready = true;
        app.s.gen_settings = g.clone();
        let draw =
            |app: &mut Studio, click| screen(&ctx, vec2(940., 540.), click, |ctx| app.queue(ctx));
        for (label, remove) in [
            ("Retry without LoRA #1", 1),
            ("Retry without LoRAs", 2),
            ("Retry", 0),
        ] {
            draw(&mut app, None);
            let screen = draw(&mut app, None);
            assert!(
                screen
                    .keys()
                    .any(|s| s.contains("ink") && s.contains("base"))
            );
            draw(&mut app, Some(screen[label]));
            assert_eq!(app.s.jobs.len(), 2, "{label}");
            let retry = app.s.jobs.pop().unwrap();
            assert_eq!(retry.variation_group, Some(9));
            assert_eq!(retry.status, Status::Waiting);
            let Task::Generate(actual, Some(42)) = retry.task else {
                panic!()
            };
            let mut expected = g.clone();
            expected.loras.drain(..remove);
            assert_eq!(*actual, expected);
            assert_eq!(app.s.gen_settings, g);
            assert_eq!(*app.s.jobs[0].rejected_lora().unwrap().1, g);
        }
        // Review the remaining pair if it still needs approval after restart.
        for (path, family) in [
            (&g.model, "Anima"),
            (&g.loras[0].path, "SDXL"),
            (&g.loras[1].path, "SDXL"),
        ] {
            let mut m = bop_not_slop::catalog::Model::default();
            m.family = family.into();
            m.path = Some(path.clone());
            app.models.push(m);
        }
        let id = app.s.jobs[0].id;
        app.retry_job(id, Retry::WithoutRejected, false);
        assert_eq!(app.retry_review, Some((id, Retry::WithoutRejected)));
        app.retry_job(id, Retry::WithoutRejected, true);
        assert_eq!(app.lora_trials.len(), 1);
        assert!(app.lora_trials.contains_key(&g.loras[1].path));
        Ok(())
    }

    #[test]
    fn retry_reviews_the_original_mismatch_without_changing_create() -> anyhow::Result<()> {
        use bop_not_slop::{
            catalog::{Kind, Model},
            generation::Lora,
        };
        let tmp = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), tmp.path().into(), Instant::now())?;
        for (name, family, kind) in [
            ("original", "SDXL", Kind::Checkpoint),
            ("ink", "SD 1.5", Kind::Lora),
        ] {
            let mut m = Model::default();
            m.kind = kind;
            m.name = name.into();
            m.family = family.into();
            m.path = Some(name.into());
            app.merge(vec![m]);
        }
        let g = Generation {
            model: "original".into(),
            loras: vec![Lora {
                path: "ink".into(),
                weight: 0.4,
            }],
            ..Default::default()
        };
        let mut j = Job::new(Task::Generate(Box::new(g), None), &[]);
        let id = j.id;
        j.status = Status::Interrupted;
        app.s.jobs.push(j);
        app.cache_ready = true;
        app.s.gen_settings.model = "different".into();
        app.retry_job(id, Retry::Exact, false);
        assert_eq!(app.retry_review, Some((id, Retry::Exact)));
        assert_eq!(app.s.jobs.len(), 1);
        app.retry_job(id, Retry::Exact, true);
        assert_eq!(app.s.jobs.len(), 2);
        assert_eq!(app.s.gen_settings.model, Path::new("different"));
        assert_eq!(app.lora_trials[Path::new("ink")], Path::new("original"));
        app.retry_job(id, Retry::Exact, false);
        assert_eq!(app.s.jobs.len(), 3);
        app.lora_trials.clear();
        app.retry_job(id, Retry::Exact, false);
        assert_eq!(app.s.jobs.len(), 3);
        assert_eq!(app.retry_review, Some((id, Retry::Exact)));
        Ok(())
    }

    #[test]
    fn character_reference_is_opt_in_and_can_be_cleared() -> anyhow::Result<()> {
        let ctx = Context::default();
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&ctx, dir.path().into(), Instant::now())?;
        ctx.style_mut(|s| s.animation_time = 0.);
        let model = dir.path().join("animagine-xl-4.0-opt.safetensors");
        let profile = dir.path().join("fox.bno-character");
        let adapter = dir.path().join("ip-adapter_sdxl_vit-h.safetensors");
        app.s.gen_settings.model = model.clone();
        let disabled = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(!disabled.contains_key("Character reference"));
        app.selected(Pick::CharacterProfile(model.clone()), profile.clone());
        assert!(app.s.gen_settings.character.is_none());
        std::fs::write(&model, b"abc")?;
        app.files.fixture(
            &model,
            &[(
                3,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )],
        );
        let closed = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(!closed.contains_key("Choose profile"));
        panel(&ctx, Some(closed["Character reference"]), |ui| {
            app.character_picker(ui)
        });
        let opened = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(opened.contains_key("Choose profile"));
        assert!(!opened.contains_key("Choose adapter"));
        assert!(app.s.gen_settings.character.is_none());

        // Exercise the same asynchronous replies as the native file dialogs.
        app.selected(Pick::CharacterProfile(model.clone()), profile.clone());
        let pending = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(pending.contains_key("Choose adapter"));
        assert!(pending.contains_key("Apache 2.0"));
        let name = generation::character_weight().name;
        let mut job = Job::new(Task::Weight(name.clone()), &app.s.jobs);
        job.status = Status::Running;
        app.s.jobs.push(job);
        let queued = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(queued.contains_key("In queue"));
        let done = app.s.jobs.last_mut().unwrap();
        done.status = Status::Done;
        done.output = Some(dir.path().join("verified.safetensors"));
        let installed = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(
            app.s
                .gen_settings
                .character
                .as_ref()
                .unwrap()
                .adapter
                .as_os_str()
                .is_empty()
        );
        panel(&ctx, Some(installed[&format!("Use {name}")]), |ui| {
            app.character_picker(ui)
        });
        assert_eq!(
            app.s.gen_settings.character.as_ref().unwrap().adapter,
            dir.path().join("verified.safetensors")
        );
        app.selected(Pick::CharacterAdapter(profile.clone()), adapter.clone());
        let c = app.s.gen_settings.character.as_ref().unwrap();
        assert_eq!(
            (&c.profile, &c.adapter, c.strength),
            (&profile, &adapter, 0.65)
        );
        let ready = panel(&ctx, None, |ui| app.character_picker(ui));
        assert!(ready.contains_key("Strength"));
        panel(&ctx, Some(ready["Clear reference"]), |ui| {
            app.character_picker(ui)
        });
        assert!(app.s.gen_settings.character.is_none());
        app.selected(Pick::CharacterAdapter(profile.clone()), adapter);
        assert!(app.s.gen_settings.character.is_none());

        let mut base = bop_not_slop::catalog::Model::default();
        base.kind = bop_not_slop::catalog::Kind::Checkpoint;
        base.path = Some(model.clone());
        app.selected(Pick::CharacterProfile(model.clone()), profile.clone());
        app.use_model(&base);
        assert!(app.s.gen_settings.character.is_some());
        base.path = Some(dir.path().join("new.safetensors"));
        app.use_model(&base);
        app.selected(Pick::CharacterProfile(model), profile);
        assert!(app.s.gen_settings.character.is_none());
        Ok(())
    }

    #[test]
    fn character_reference_requires_a_standard_sdxl_checkpoint() {
        let mut g = Generation {
            model: "local.safetensors".into(),
            ..Default::default()
        };
        for family in ["SDXL 1.0", "Pony", "Illustrious", "Animagine XL"] {
            assert!(character::unavailable(&g, family).is_none());
        }
        for family in ["NoobAI", "SD 1.5", "Flux.1 D", "Unknown"] {
            assert!(character::unavailable(&g, family).is_some());
        }
        for file in [
            "local.gguf",
            "NoobAI-XL-vpred.safetensors",
            "refiner.safetensors",
        ] {
            g.model = file.into();
            assert!(character::unavailable(&g, "SDXL").is_some());
        }
        g.model = "animagine-xl-4.0-opt.safetensors".into();
        assert!(character::unavailable(&g, "Unknown").is_none());
        g.effects.hires = true;
        assert!(character::unavailable(&g, "SDXL").is_some());
        g.effects.hires = false;
        g.split_model = true;
        assert!(character::unavailable(&g, "SDXL").is_some());
    }

    #[test]
    fn export_menu_opens_for_create_and_history() -> anyhow::Result<()> {
        for wide in [false, true] {
            let ctx = Context::default();
            let dir = tempfile::tempdir()?;
            let mut studio = Studio::new(&ctx, dir.path().into(), Instant::now())?;
            ctx.style_mut(|s| s.animation_time = 0.);
            let mut frame = |click| {
                panel(&ctx, click, |ui| {
                    studio.export_menu(ui, Path::new("sample.png"), wide)
                })
            };
            let labels = frame(None);
            assert!(!labels.contains_key("JPEG"));
            frame(Some(labels[if wide { "Export image" } else { "Export" }]));
            frame(None);
            let menu = frame(None);
            for label in ["PNG", "WebP", "TIFF", "BMP", "JPEG", "JPEG quality"] {
                assert!(menu.contains_key(label), "Missing {label} in {menu:?}");
                assert!(menu[label].x < 300. && menu[label].y < 480.);
            }
        }
        Ok(())
    }
}
