use crate::{app::*, sky::*, ui::*};
use bop_not_slop::{
    catalog::Kind,
    generation::{self, Generation},
    runtime::*,
    training,
};
use eframe::egui::*;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

impl Studio {
    pub fn settings(&mut self, ctx: &Context) {
        let c = accent(self.s.view.theme);
        CentralPanel::default().frame(Frame::new().inner_margin(20)).show(ctx,|ui|{
            ScrollArea::vertical().show(ui,|ui|{
                ui.columns(3,|cols|{
                    card().show(&mut cols[0],|ui|{
                        ui.set_min_width(ui.available_width());
                        section(ui,"01   /   Generation");
                        title(ui,"Choose an engine");
                        hint(ui,format!("{}\nNative sd-cli  ·  {}",self.hardware,generation::RELEASE));
                        if !self.installing(false)&&!self.installing(true)&&!bop_not_slop::bootstrap::plan(&self.s.workers).is_empty()&&full(ui,"Set up missing components").clicked(){
                            self.s.setup_attempted=false; self.ctx.request_repaint();
                        }
                        if self.installing(false){hint(ui,"Renderer setup in progress. View Queue for details.");}
                        else if self.s.workers.renderer.as_os_str().is_empty(){hint(ui,"Choose Vulkan for general GPU support. CUDA requires compatible NVIDIA drivers. CPU is slower.");}

                        else{hint(ui,format!("Active   ·   {}",self.s.workers.renderer.display()));}
                        for e in generation::engines(){
                            rule(ui);
                            ui.label(&e.name);
                            if !self.installing(false)&&full(ui,&format!("Install   ·   {}",bytes(e.bytes))).clicked(){self.enqueue(Task::Renderer(e.name));}
                        }
                        if full(ui,"Locate sd-cli").clicked(){self.pick(Pick::Renderer);}
                        ui.hyperlink_to("Renderer source & license  ↗","https://github.com/leejet/stable-diffusion.cpp");
                        rule(ui);
                        section(ui,"Training");
                        hint(ui,format!("Plakat {}  ·  choose a build compatible with your device.",training::VERSION));
                        if self.installing(true){hint(ui,"Trainer setup in progress. View Queue for details.");}
                        if !self.s.workers.trainer.as_os_str().is_empty(){hint(ui,self.s.workers.trainer.display().to_string());}
                        for (label,cuda) in [(training::CUDA_ENGINE_INFO,true),(training::ENGINE_INFO,false)]{
                            if !label.is_empty()&&!self.installing(true)&&full(ui,&format!("Install  ·  {label}")).clicked(){self.enqueue(Task::Trainer(cuda));}
                        }
                        if full(ui,"Locate Plakat").clicked(){self.pick(Pick::Trainer);}
                        hint(ui,"Only choose trusted executables. Both workers run with your local permissions.");
                        ui.hyperlink_to("Trainer source & license  ↗","https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/tree/downloads/v0.1.1/trainer-licenses");
                        rule(ui);
                        section(ui,"SD 1.5 training base");
                        hint(ui,"Optional download for offline training. Includes the CLIP tokenizer. Review both sources first.");
                        ui.hyperlink_to("SD 1.5 model & terms  ↗","https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5");
                        ui.hyperlink_to("CLIP tokenizer  ↗","https://huggingface.co/openai/clip-vit-large-patch14");
                        if full(ui,"Prepare training files   ·   2.14 GB").clicked(){self.enqueue(Task::TrainingBase);}
                    });
                    card().show(&mut cols[1],|ui|{
                        ui.set_min_width(ui.available_width());
                        section(ui,"02   /   Weights");
                        title(ui,"Start small");
                        hint(ui,"Use your own models or review the terms before downloading each optional file.");
                        if primary(ui,"Index an existing folder",c).clicked(){self.pick(Pick::Folder);}
                        for w in generation::starter_weights(){
                            rule(ui);title(ui,&w.name);
                            hint(ui,if w.name.starts_with("SDXS"){"Quick 512 px drafts. Set steps and guidance to 1. Detail is limited."}else{"Region detector for Create. The newest download becomes active."});
                            ui.hyperlink_to(format!("{}   ·   Model card  ↗",w.license),&w.source);
                            if full(ui,&format!("Download   ·   {}",bytes(w.bytes))).clicked(){self.enqueue(Task::Weight(w.name));}
                        }
                        rule(ui);
                        hint(ui,"Downloads and local jobs appear in Queue.");
                        if full(ui,"Open queue").clicked(){self.s.page=Page::Queue;}
                    });
                    card().show(&mut cols[2],|ui|{
                        ui.set_min_width(ui.available_width());
                        section(ui,"03   /   Preferences");
                        title(ui,&format!("Bop Not Slop  {}",bop_not_slop::updates::CURRENT));
                        ui.checkbox(&mut self.s.updates.automatic,"Check for updates daily");
                        if self.checking_updates{hint(ui,"Checking GitHub…");}
                        else{
                            hint(ui,self.s.updates.status(stamp()));
                            if full(ui,"Check now").clicked(){self.check_updates();}
                        }
                        ui.hyperlink_to("Release notes & downloads  ↗",bop_not_slop::updates::PAGE);
                        ui.hyperlink_to("Third-party notices  ↗","https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/tree/downloads/v0.1.1");
                        rule(ui);
                        title(ui,"Workspace");
                        hint(ui,format!("First UI pass   ·   {:.0} ms",self.elapsed));
                        hint(ui,self.root.display().to_string());
                        if let Ok(n)=fs2::available_space(&self.root){row(ui,"Free space",&bytes(n));}
                        if full(ui,"Show data folder").clicked(){self.open(self.root.clone());}
                        rule(ui);
                        section(ui,"Accounts");
                        hint(ui,"Optional API keys stay in memory until you exit. Use a separate key for each source.");
                        for (i,name) in ["Civitai","Civitai.red"].iter().enumerate(){
                            ui.label(*name);
                            ui.add(TextEdit::singleline(&mut self.tokens[i]).password(true).hint_text("API key").desired_width(f32::INFINITY));
                        }
                        rule(ui);
                        section(ui,"Motion");
                        ui.checkbox(&mut self.s.view.reduced,"Reduced motion");
                        ui.checkbox(&mut self.s.view.animate,"Rotate galaxy");
                        hint(ui,"Drag to rotate. Use arrows to select a model and / to search.");
                        rule(ui);

                        hint(ui,"Your prompts, training images and history stay on this device. Provider searches and downloads require network access.");
                    });
                });
            });
        });
    }
    pub fn queue(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        CentralPanel::default().frame(Frame::new().inner_margin(22)).show(ctx,|ui|{
            ui.heading("Queue");
            hint(ui,"One job runs at a time to limit memory pressure. An interrupted job waits for your approval to retry.");
            if self.s.jobs.is_empty(){hint(ui,"No jobs yet. Create an image or add a model to begin.");}
            let mut retry=None;let mut open=None;
            ScrollArea::vertical().show(ui,|ui|{
                for j in self.s.jobs.iter_mut().rev(){
                    card().show(ui,|ui|{
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui|{
                            ui.label(RichText::new(format!("{:?}",j.status)).color(if j.status==Status::Failed{Color32::LIGHT_RED}else{col}));
                            title(ui,&j.task.title());
                            if j.millis>0{hint(ui,format!("{:.2} s",j.millis as f64/1e3));}
                            if matches!(j.status,Status::Interrupted|Status::Cancelled|Status::Failed)&&ui.button("Retry").clicked(){retry=Some(j.task.clone());}
                            if j.status==Status::Waiting&&ui.button("Remove").clicked(){j.status=Status::Cancelled;}
                            if let Some(out)=&j.output{
                                if ui.button("Show folder").clicked(){open=out.parent().map(|d|d.to_owned());}
                                if matches!(j.task,Task::Generate(..))&&ui.button("View image").clicked(){self.s.viewing=Some(j.id);self.show_source=false;self.s.page=Page::Create;}
                            }
                        });
                        if !j.note.is_empty(){ui.label(&j.note);}
                        if let Some(active)=&self.active&&active.id==j.id{
                            let (a,b)=active.progress;
                            ui.horizontal(|ui|{
                                if ui.button("Cancel").clicked(){active.cancel.store(true,Ordering::Relaxed);}
                                if b>0{
                                    ui.add(ProgressBar::new((a as f32/b as f32).min(1.)).desired_width(260.).show_percentage().fill(col));
                                    hint(ui,format!("{a} / {b}"));
                                }else{hint(ui,"Preparing or waiting for the engine");}
                                hint(ui,format!("{:.1} s",active.start.elapsed().as_secs_f32()));
                            });
                        }
                    });
                }
            });
            if let Some(t)=retry{self.enqueue(t);}
            if let Some(p)=open{self.open(p);}
        });
    }
    fn open(&self, p: PathBuf) {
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
    fn submit(&mut self) {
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
        if let Some(base) = self
            .models
            .iter()
            .find(|m| m.path.as_ref() == Some(&g.model))
        {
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
                if ui.link("Open recipe").clicked() {
                    self.pick(Pick::LoadRecipe);
                }
                let g = &mut self.s.gen_settings;
                section(ui, "Base model");
                ComboBox::from_id_salt("base")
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
                            .filter(|m| m.kind != Kind::Lora && m.path.is_some())
                        {
                            let path = m.path.as_ref().unwrap();
                            if ui
                                .selectable_label(g.model == *path, short(&m.name, 28))
                                .on_hover_text(path.display().to_string())
                                .clicked()
                            {
                                g.model = path.clone();
                                if m.family == "SDXS" {
                                    draft(g);
                                }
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
                            if ui.small_button("×").clicked() {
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
                            && ui
                                .small_button("+  Insert trigger words")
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
                if full(ui, "+   Choose LoRA").clicked() {
                    self.clear_filters();
                    self.kind = Kind::Lora;
                    self.s.page = Page::Library;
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
                let g = &mut self.s.gen_settings;
                section(ui, "Sampling");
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
                rule(ui);
                section(ui, "Performance");
                ui.checkbox(&mut g.low_memory, "Save memory")
                    .on_hover_text("Offload and tile supported operations. This can reduce speed.");
                hint(ui, "Denoising cache");
                combo(ui, "cache", &mut g.cache, generation::CACHES);
                if g.cache != "off" {
                    hint(
                        ui,
                        "Approximate caching may change details. Use ucache for UNet and easycache for DiT.",
                    );
                }
                ui.collapsing("Device & limits", |ui| {
                    combo(ui, "backend", &mut g.backend, generation::BACKENDS);
                    ui.add(
                        DragValue::new(&mut g.vram_gb)
                            .range(0..=1024)
                            .suffix(" GB VRAM"),
                    );
                    ui.add(
                        DragValue::new(&mut g.threads)
                            .range(0..=512)
                            .suffix(" CPU threads"),
                    );
                    hint(ui, "0 uses engine defaults.");
                });
                ui.collapsing("Separate weights", |ui| {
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
                        if !self.show_source && ui.button("Export PNG").clicked() {
                            self.pick(Pick::Export(path));
                        }
                        if ui.button("History").clicked() {
                            self.s.page = Page::History;
                        }
                    });
                } else {
                    let r = ui.available_rect_before_wrap();
                    let t = if self.s.view.reduced {
                        0.
                    } else {
                        ctx.input(|i| i.time) as f32
                    };
                    self.sky
                        .orbit(ui.painter(), r.center() - vec2(0., 65.), 50., col, t);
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
    pub fn train(&mut self, ctx: &Context) {
        let c = accent(self.s.view.theme);
        show_panel(ctx, true, 310., "dataset", |ui| {
            section(ui, "01   /   Dataset");
            title(ui, "Train a style LoRA");
            hint(
                ui,
                "Choose a normal folder with at least three images. Originals stay untouched.",
            );
            if primary(ui, "Choose image folder", c).clicked() {
                self.pick(Pick::Dataset);
            }
            if !self.s.training.folder.as_os_str().is_empty() {
                ui.add(Label::new(self.s.training.folder.display().to_string()).wrap());
                if ui.button("Rescan images").clicked() {
                    self.inspect();
                }
            }
            if let Some(data) = &self.data {
                row(ui, "Ready", &format!("{} images", data.samples.len()));
                for warning in data.warnings.iter().take(5) {
                    hint(ui, warning);
                }
                rule(ui);
                ScrollArea::vertical().max_height(245.).show_rows(
                    ui,
                    28.,
                    data.samples.len(),
                    |ui, range| {
                        for i in range {
                            ui.selectable_value(
                                &mut self.pic,
                                i,
                                short(&filename(&data.samples[i].path), 28),
                            );
                        }
                    },
                );
            }
            rule(ui);
            hint(
                ui,
                "Export a Kohya dataset config to use the same folder with other trainers.",
            );
            if full(ui, "Export dataset.toml").clicked() {
                self.pick(Pick::Kohya(self.s.training.clone()));
            }
        });
        show_panel(ctx, false, 311., "training", |ui| {
            section(ui, "02   /   Settings");
            let t = &mut self.s.training;
            title(ui, "Base family");
            combo(ui, "trainbase", &mut t.base, &["sdxl", "sd15", "sd21"]);
            hint(
                ui,
                "First use downloads the selected base from Hugging Face. Allow several GB of free space.",
            );
            ui.hyperlink_to(
                "Review base terms  ↗",
                match t.base.as_str() {
                    "sdxl" => "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
                    "sd21" => "https://huggingface.co/nlightcho/stable-diffusion-2-1",
                    _ => "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
                },
            );
            section(ui, "Trigger phrase");
            ui.add(TextEdit::singleline(&mut t.trigger).desired_width(f32::INFINITY));
            ui.checkbox(&mut t.captions, "Use .txt captions with trigger");
            hint(ui, "Per image captions require the Bop trainer.");
            ui.add(Slider::new(&mut t.repeats, 1..=100).text("Repeats"));
            ui.add(Slider::new(&mut t.rank, 1..=64).text("Rank"));
            ui.add(
                Slider::new(&mut t.size, 128..=1024)
                    .step_by(64.)
                    .text("Pixels"),
            );
            ui.horizontal(|ui| {
                ui.label("Learning rate");
                ui.add(
                    DragValue::new(&mut t.lr)
                        .speed(0.000001)
                        .fixed_decimals(6)
                        .range(0.0000001..=0.01),
                );
            });
            let resume = optional_file(ui, "Resume weights", &mut t.resume);
            hint(
                ui,
                "Smaller crops save memory but can lose fine detail. Higher rank adds capacity and memory cost.",
            );
            rule(ui);
            let count = self.data.as_ref().map_or(0, |d| d.samples.len());
            let estimate = training::memory_gib(t, count);
            row(
                ui,
                "Training steps",
                &(count * t.repeats as usize).to_string(),
            );
            row(ui, "GPU memory estimate", &format!("~{estimate} GiB"));
            if filename(&self.s.workers.trainer).starts_with("bop-trainer") {
                hint(
                    ui,
                    "CPU training is experimental. It uses system RAM and can take much longer than GPU training. Try SD 1.5 with 256 px first.",
                );
            }
            if filename(&self.s.workers.trainer)
                .to_lowercase()
                .contains("cuda")
                && self.vram > 0
                && estimate * 1024 > self.vram
            {
                ui.colored_label(Color32::LIGHT_RED, "Estimate exceeds free NVIDIA VRAM.");
            }
            if resume {
                self.pick(Pick::Resume);
            }
            if self.s.workers.trainer.as_os_str().is_empty() && self.installing(true) {
                hint(ui, "Preparing your trainer…");
            } else if self.s.workers.trainer.as_os_str().is_empty() {
                if full(ui, "Set up the trainer").clicked() {
                    self.s.page = Page::Setup;
                }
            } else {
                hint(
                    ui,
                    format!("Trainer   ·   {}", filename(&self.s.workers.trainer)),
                );
                if ui
                    .add_enabled_ui(count >= 3, |ui| primary(ui, "Train LoRA", c))
                    .inner
                    .clicked()
                {
                    self.enqueue(Task::Train(self.s.training.clone()));
                }
            }
            if self.active.is_some() && ui.link("Open queue").clicked() {
                self.s.page = Page::Queue;
            }
        });
        CentralPanel::default()
            .frame(Frame::new().inner_margin(20))
            .show(ctx, |ui| {
                let sample = self
                    .data
                    .as_ref()
                    .and_then(|d| d.samples.get(self.pic))
                    .cloned();
                if let Some(s) = sample {
                    row(
                        ui,
                        &short(&filename(&s.path), 25),
                        &format!("{} × {}", s.width, s.height),
                    );
                    if let Some(t) = self.texture(Some(&s.path), None, 1024) {
                        picture(
                            ui,
                            &t,
                            vec2(
                                ui.available_width(),
                                (ui.available_height() - 150.).max(20.),
                            ),
                        );
                    }
                    section(ui, "Caption preview");
                    ScrollArea::vertical().show(ui, |ui| {
                        ui.label(
                            s.caption
                                .as_deref()
                                .unwrap_or("No sidecar caption. The trigger phrase will be used."),
                        );
                    });
                } else {
                    let r = ui.available_rect_before_wrap();
                    self.sky
                        .orbit(ui.painter(), r.center() - vec2(0., 50.), 41., c, 1.14);
                    ui.painter().text(
                        r.center() + vec2(0., 30.),
                        Align2::CENTER_CENTER,
                        "Drop an image folder here",
                        strong(18.),
                        TEXT,
                    );
                    ui.painter().text(
                        r.center() + vec2(0., 64.),
                        Align2::CENTER_CENTER,
                        "PNG     JPG     WebP",
                        FontId::proportional(13.),
                        MUTED,
                    );
                }
            });
    }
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
        show_panel(ctx, false, 292., "recipe", |ui| {
            section(ui, "Recipe");
            title(ui, &filename(&g.model));
            ui.label(&g.prompt);
            row(ui, "Canvas", &format!("{} × {}", g.width, g.height));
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
            if full(ui, "Compare with this image").clicked() {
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
            if let Some(path) = &job.output
                && full(ui, "Export PNG").clicked()
            {
                self.pick(Pick::Export(path.clone()));
            }
        });
        CentralPanel::default()
            .frame(Frame::new().inner_margin(14))
            .show(ctx, |ui| {
                let mut paths: Vec<_> = job.output.into_iter().collect();
                if let Some(other) = self.out(self.s.compare)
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
