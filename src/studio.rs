mod effects;
pub(crate) mod memory;
use crate::{
    app::*,
    icons::{self, Icon},
    sky::*,
    ui::*,
};
use bop_not_slop::{
    catalog::Kind,
    export::Format,
    generation::{self, Generation},
    runtime::*,
};
use eframe::egui::*;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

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

    pub fn queue(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        CentralPanel::default().frame(Frame::new().inner_margin(22)).show(ctx,|ui|{
            ui.heading("Queue");
            hint(ui,"One job runs at a time to limit memory pressure. An interrupted job waits for your approval to retry.");
            if self.s.jobs.is_empty(){hint(ui,"No jobs yet. Create an image or add a model to begin.");}
            let mut retry=None;let mut open=None;let mut review=None;
            ScrollArea::vertical().show(ui,|ui|{
                for j in self.s.jobs.iter_mut().rev(){
                    card().show(ui,|ui|{
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui|{
                            ui.label(RichText::new(format!("{:?}",j.status)).color(if j.status==Status::Failed{Color32::LIGHT_RED}else{col}));
                            title(ui,&j.task.title());
                            if j.millis>0{hint(ui,format!("{:.2} s",j.millis as f64/1e3));}
                            if matches!(j.status,Status::Interrupted|Status::Cancelled|Status::Failed)&&ui.button("Retry").clicked(){retry=Some(j.task.clone());}
                            if j.status==Status::Waiting&&ui.button("Remove").clicked(){j.status=Status::Cancelled;
                                if let Task::Generate(_,Some(parent))=j.task {review=Some(parent);}
                            }
                            if let Some(out)=&j.output{
                                if ui.button("Show folder").clicked(){open=out.parent().map(|d|d.to_owned());}
                                if matches!(j.task,Task::Generate(..))&&ui.button("View image").clicked(){self.s.viewing=Some(j.id);self.show_source=false;self.s.page=Page::Create;}
                            }
                        });
                        if !j.note.is_empty(){ui.label(&j.note);}
                        if let Some(active)=&self.active&&active.id==j.id{
                            let (a,b)=active.progress;
                            ui.horizontal_wrapped(|ui|{
                                if ui.button("Cancel").clicked(){active.cancel.store(true,Ordering::Relaxed);}
                                if b>0{
                                    ui.add(ProgressBar::new((a as f32/b as f32).min(1.)).desired_width(260.).show_percentage().fill(col));
                                    hint(ui,format!("{a} / {b}"));
                                }else{hint(ui,"Preparing or waiting for the engine");}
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
            if let Some(parent)=review{self.check_samples(parent);}
            if let Some(t)=retry{self.enqueue(t);}
            if let Some(p)=open{self.open(p);}
        });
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
        if self.s.workers.renderer.as_os_str().is_empty() && !self.installing(false) {
            self.s.page = Page::Setup;
            self.error("Install or locate a renderer first.");
            return;
        }
        if g.model.as_os_str().is_empty() {
            self.error("Choose a base model, or use the SDXS download in Setup.");
            return;
        }
        if let Err(e) = g.validate() {
            self.error(e.to_string());
            return;
        }
        let base = self
            .models
            .iter()
            .find(|m| m.path.as_ref() == Some(&g.model));
        if let Err(err) = g
            .effects
            .check_family(base.map_or("", |m| m.family.as_str()))
        {
            self.error(err.to_string());
            return;
        }
        if let Some(base) = base {
            if let Some((w, h)) = crate::presets::canvas_suggestion(&g, &base.family)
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
                    "Use Fit · {w} × {h} under Canvas. This renderer needs 64 px increments."
                ));
                return;
            }
            for l in &g.loras {
                if self
                    .models
                    .iter()
                    .find(|m| m.path.as_ref() == Some(&l.path))
                    .is_some_and(|m| m.compatible(base) == Some(false))
                {
                    self.error(format!(
                        "{} needs a different base model.",
                        filename(&l.path)
                    ));
                    return;
                }
            }
        }
        if g.init.is_some() && !self.boxes.is_empty() {
            if g.effects.detail || g.effects.regional {
                self.error("Clear manual masks before using auto detail or regional prompts.");
                return;
            }
            let file = self.root.join(format!("mask-{}.png", stamp()));
            let buf = match bop_not_slop::region_mask::region_mask(g.width, g.height, &self.boxes) {
                Ok(buf) => buf,
                Err(e) => {
                    self.error(e);
                    return;
                }
            };
            let Some(img) = image::GrayImage::from_raw(g.width, g.height, buf) else {
                self.error("Mask size mismatch");
                return;
            };
            if let Err(e) = img.save(&file) {
                self.error(format!("Could not save mask. {e}"));
                return;
            }
            g.mask = Some(file);
        }
        self.enqueue(Task::Generate(Box::new(g), self.s.parent));
    }
    fn detect(&mut self) {
        if let (Some(det), Some(src)) = (self.s.detector.clone(), self.s.gen_settings.init.clone())
        {
            let exe = self.s.workers.renderer.clone();
            self.say("Finding regions on this device…");
            self.spawn(move || {
                let mut d = generation::detector(&exe, &det, &src, 0.3)?;
                run(
                    &mut d.command,
                    &AtomicBool::new(false),
                    |_| None,
                    &mut |_, _| {},
                )?;
                Ok(Msg::Detected(src, d.finish()?))
            });
        } else {
            self.error("Choose a source image and a face or hand detector from Setup.");
        }
    }
    pub fn create(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        let compact = ctx.screen_rect().width() < 1160.;
        show_panel(
            ctx,
            true,
            if compact { 284. } else { 340. },
            "compose",
            |ui| {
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
                let g = &mut self.s.gen_settings;
                section(ui, "Base model");
                ComboBox::from_id_salt("base")
                    .icon(icons::combo_arrow)
                    .width(ui.available_width())
                    .selected_text(if g.model.as_os_str().is_empty() {
                        "Choose a checkpoint".to_owned()
                    } else {
                        short(&filename(&g.model), 26)
                    })
                    .show_ui(ui, |ui| {
                        for m in self
                            .models
                            .iter()
                            .filter(|m| m.kind == Kind::Checkpoint && m.path.is_some())
                        {
                            let path = m.path.as_ref().unwrap();
                            if ui
                                .selectable_label(g.model == *path, short(&m.name, 28))
                                .on_hover_text(path.display().to_string())
                                .clicked()
                            {
                                crate::presets::choose_checkpoint(g, m, &self.models);
                            }
                        }
                    });
                if g.model.as_os_str().is_empty() && ui.link("Browse models").clicked() {
                    self.s.page = Page::Discover;
                }
                section(ui, "Prompt");
                ui.add(
                    TextEdit::multiline(&mut g.prompt)
                        .desired_width(f32::INFINITY)
                        .desired_rows(5)
                        .margin(Margin::same(10))
                        .hint_text("Describe the scene, light and details…"),
                );
                ui.add(
                    TextEdit::multiline(&mut g.negative)
                        .desired_width(f32::INFINITY)
                        .desired_rows(2)
                        .margin(Margin::same(10))
                        .hint_text("Negative prompt"),
                );
                section(ui, "LoRA stack");
                let mut remove = None;
                for (i, l) in g.loras.iter_mut().enumerate() {
                    ui.push_id(i, |ui| {
                        let m = self
                            .models
                            .iter()
                            .find(|m| m.path.as_ref() == Some(&l.path));
                        ui.horizontal(|ui| {
                            if Icon::Close.button(ui, "Remove LoRA").clicked() {
                                remove = Some(i);
                            }
                            ui.label(short(
                                &m.map_or_else(|| filename(&l.path), |m| m.name.clone()),
                                22,
                            ));
                        });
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
                    g.loras.remove(i);
                }
                if Icon::Add.full(ui, "Choose LoRA").clicked() {
                    self.browse_loras();
                }
                rule(ui);
                let g = &mut self.s.gen_settings;
                section(ui, "Canvas");
                ui.horizontal_wrapped(|ui| {
                    for n in [512, 768, 1024] {
                        if pill(ui, &n.to_string(), g.width == n && g.height == n, col).clicked() {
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
                    ui.label("Seed");
                    ui.add(DragValue::new(&mut g.seed).speed(1));
                    if ui.button("Shuffle").clicked() {
                        g.seed = (stamp() as u32).wrapping_mul(2654435761);
                    }
                });
                if primary(
                    ui,
                    if g.init.is_some() {
                        "Refine image"
                    } else {
                        "Generate"
                    },
                    col,
                )
                .clicked()
                {
                    self.submit();
                }
                if let Some(a) = &self.active {
                    let (x, y) = a.progress;
                    if y > 0 {
                        ui.add(ProgressBar::new(x as f32 / y as f32).show_percentage());
                    }
                    if ui.link("Working    /    Open queue").clicked() {
                        self.s.page = Page::Queue;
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
                ui.add(Slider::new(&mut g.steps, 1..=100).text("Steps"));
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
                rule(ui);
                section(ui, "Refine");
                let before = g.init.clone();
                if optional_file(ui, "Source image", &mut g.init) {
                    pick = Some(Pick::Init);
                }
                if before.is_some() && g.init.is_none() {
                    self.boxes.clear();
                    g.mask = None;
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
                let acquire = effects::tools(
                    ui,
                    g,
                    family,
                    self.s.detector.as_deref(),
                    &self.s.jobs,
                    &mut pick,
                );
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
                if self.live_canvas(ui) {
                    return;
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
                            "Preparing the renderer…"
                        } else {
                            "Choose a renderer in Setup"
                        }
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
        show_panel(ctx, true, 292., "runs", |ui| {
            section(ui, "Saved images");
            if ids.is_empty() {
                hint(ui, "Completed images and their recipes will appear here.");
            }
            for (n, &i) in ids.iter().enumerate() {
                let j = &self.s.jobs[i];
                let label = format!("{}   ·   {}", ids.len() - n, short(&j.task.title(), 34));
                if ui.selectable_label(self.history == n, label).clicked() {
                    self.history = n;
                }
            }
        });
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
        let before_id = Id::new(("before-detail", job.id));
        let mut show_before = ctx.data(|d| d.get_temp::<bool>(before_id).unwrap_or(false));
        let original = job
            .output
            .as_ref()
            .map(|p| p.with_extension("original.png"));
        show_panel(ctx, false, 292., "recipe", |ui| {
            section(ui, "Recipe");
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
                row(
                    ui,
                    "Auto detail",
                    &g.effects
                        .detector
                        .as_deref()
                        .map(filename)
                        .unwrap_or_default(),
                );
            }
            row(ui, "Seed", &g.seed.to_string());
            row(ui, "Steps", &g.steps.to_string());
            row(ui, "CFG", &g.cfg.to_string());
            row(ui, "Sampler", &g.sampler);
            row(ui, "Time", &format!("{:.2} s", job.millis as f64 / 1000.));
            if let Some(id) = parent {
                row(ui, "Parent", &id.to_string());
            }
            for l in &g.loras {
                row(ui, &short(&filename(&l.path), 16), &l.weight.to_string());
            }
            rule(ui);
            if primary(ui, "Open as new branch", c).clicked() {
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
                ui.columns(paths.len().max(1), |cols| {
                    for (i, path) in paths.iter().enumerate() {
                        let ui = &mut cols[i];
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

    #[test]
    fn export_menu_opens_for_create_and_history() -> anyhow::Result<()> {
        for wide in [false, true] {
            let ctx = Context::default();
            let dir = tempfile::tempdir()?;
            let mut studio = Studio::new(&ctx, dir.path().into(), Instant::now())?;
            ctx.style_mut(|s| s.animation_time = 0.);
            let mut frame = |click: Option<Pos2>| {
                let mut input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(300., 480.))),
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
                let out = ctx.run(input, |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        studio.export_menu(ui, Path::new("sample.png"), wide)
                    });
                });
                out.shapes
                    .into_iter()
                    .filter_map(|shape| match shape.shape {
                        Shape::Text(t) => {
                            Some((t.galley.text().to_owned(), t.pos + t.galley.size() / 2.))
                        }
                        _ => None,
                    })
                    .collect::<HashMap<_, _>>()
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
