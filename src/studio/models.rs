use super::*;
use bop_not_slop::catalog::{Kind, Model};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fit {
    Match,
    Related,
    Unclear,
    Mismatch,
}

pub(super) fn fit(model: &Model, base: Option<&Model>) -> Fit {
    let Some(base) = base else {
        return Fit::Unclear;
    };
    match model.compatible(base) {
        Some(true) => Fit::Match,
        Some(false) => Fit::Mismatch,
        None if model.compatible(model).is_some() && base.compatible(base).is_some() => {
            Fit::Related
        }
        None => Fit::Unclear,
    }
}

pub(super) fn alternative_base(ui: &mut Ui, adapter: &Model, models: &[Model]) -> Option<usize> {
    let mut selected = None;
    let button = ui.small_button("Switch base…").on_hover_text(
        "Choose a matching or related base from your Library. Keep this LoRA in the stack.",
    );
    Popup::menu(&button)
        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_width(275.);
            ScrollArea::vertical().max_height(215.).show(ui, |ui| {
                let mut any = false;
                for (i, m) in models.iter().enumerate() {
                    if m.kind != Kind::Checkpoint
                        || !matches!(fit(adapter, Some(m)), Fit::Match | Fit::Related)
                    {
                        continue;
                    }
                    let Some(path) = &m.path else { continue };
                    any = true;
                    if ui
                        .add(Button::new(format!("{} · {}", m.name, m.family)).truncate())
                        .on_hover_text(path.display().to_string())
                        .clicked()
                    {
                        selected = Some(i);
                        ui.close();
                    }
                }
                if !any {
                    hint(
                        ui,
                        format!(
                            "Add a {} checkpoint or a related base under Base model.",
                            adapter.family
                        ),
                    );
                }
            });
        });
    selected
}

impl Studio {
    pub(crate) fn needs_lora_review(&self, model: &Model, base: &Model) -> bool {
        fit(model, Some(base)) == Fit::Mismatch
            && model
                .path
                .as_ref()
                .is_none_or(|path| self.lora_trials.get(path) != base.path.as_ref())
    }

    pub(super) fn model_actions(&mut self, ui: &mut Ui, kind: Kind) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 10.;
            if ui.link("Add folder")
                .on_hover_text("Find base models and LoRAs in this folder and its subfolders. Files stay in place.")
                .clicked() {
                self.pick(Pick::Folder);
            }
            if ui.link("Add file").on_hover_text("Open a .safetensors or .gguf file directly in Create.").clicked() {
                self.pick(Pick::File);
            }
            if kind == Kind::Checkpoint && self.current_checkpoint().is_some()
                && ui.link("Uninstall").on_hover_text("Review the selected model and its file before removing it.").clicked()
                && let Some(m)=self.current_checkpoint().cloned() {
                self.request_model_removal(&m);
            }
            if ui.link("Discover").on_hover_text("Browse models online. You can also open Discover in the top bar.").clicked() {
                self.discover_models(kind);
            }
        });
    }

    pub(super) fn base_picker(&mut self, ui: &mut Ui) {
        let selected = self.current_checkpoint();
        let selected_text = selected.map(|m| m.name.clone());
        let g = &mut self.s.gen_settings;
        let mut bases = self
            .models
            .iter()
            .filter(|m| m.kind == Kind::Checkpoint && m.path.is_some())
            .peekable();
        if bases.peek().is_some() || !g.model.as_os_str().is_empty() {
            ComboBox::from_id_salt("base")
                .icon(icons::combo_arrow)
                .width(ui.available_width())
                .truncate()
                .selected_text(if g.model.as_os_str().is_empty() {
                    "Choose a base model".to_owned()
                } else {
                    selected_text.unwrap_or_else(|| filename(&g.model))
                })
                .show_ui(ui, |ui| {
                    for m in bases {
                        let path = m.path.as_ref().unwrap();
                        if ui
                            .selectable_label(
                                g.model == *path,
                                format!("{} · {}", short(&m.name, 32), m.family),
                            )
                            .on_hover_text(format!("{}\n{}", m.family, path.display()))
                            .clicked()
                        {
                            crate::presets::choose_checkpoint(g, m, &self.models);
                        }
                    }
                })
                .response
                .on_hover_text(g.model.display().to_string());
        } else {
            if ui
                .link("Try the starter model")
                .on_hover_text(
                    "Review SDXS for quick 512 px drafts. You choose whether to download it.",
                )
                .clicked()
            {
                self.starter_options();
            }
        }
        if self.missing(Slot::Model) {
            ui.colored_label(Color32::LIGHT_RED, "Base model unavailable")
                .on_hover_text("Reconnect the drive or use Add file to select another checkpoint.");
            if ui.link("Check again").clicked() {
                self.recheck(Slot::Model);
            }
        }
        self.model_actions(ui, Kind::Checkpoint);
        if let Some(missing) = self.anima_requirements() {
            self.anima_setup(ui, missing);
        }
    }

    pub(crate) fn anima_requirements(&self) -> Option<[bool; 2]> {
        let [llm, vae] = self.checked(Slot::Model)?.anima_missing?;
        let g = &self.s.gen_settings;
        Some([llm && g.llm.is_none(), vae && g.vae.is_none()])
    }

    fn anima_setup(&mut self, ui: &mut Ui, required: [bool; 2]) {
        if !required.contains(&true) {
            ui.weak("Anima · Files selected")
                .on_hover_text("BNO uses the text encoder and VAE for this render only. Your choices in Separate weights take priority.");
            return;
        }
        let mut total = 0;
        let mut pending = Vec::new();
        for (weight, missing) in generation::anima_weights().into_iter().zip(required) {
            if !missing {
                continue;
            }
            if self.s.jobs.iter().any(|j| {
                matches!(&j.task, Task::Weight(name) if *name == weight.name)
                    && matches!(j.status, Status::Running | Status::Waiting)
            }) {
                if ui.link("Anima setup · View queue").clicked() {
                    self.s.page = Page::Queue;
                }
                return;
            }
            total += weight.bytes;
            pending.push(weight);
        }
        if let Some(first) = pending.first() {
            let help = pending
                .iter()
                .map(|w| w.name.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let install = full(ui, &format!("Set up Anima · {}", bytes(total)))
                .on_hover_text(format!("Download and verify the missing files for this model.\n{help}\nAlready have them? Choose them in Separate weights."))
                .clicked();
            icons::external_link(ui, &first.license, &first.source);
            if install {
                for weight in pending {
                    self.enqueue(Task::Weight(weight.name));
                }
            }
        }
    }

    pub(super) fn lora_picker(&mut self, ui: &mut Ui) {
        let count = self
            .models
            .iter()
            .filter(|m| m.kind == Kind::Lora && m.path.is_some())
            .count();
        if count > 0 {
            let button = Icon::Add.full(ui, &format!("Choose LoRA  ·  {count}"));
            if button.clicked() {
                self.local_query.clear();
            }
            Popup::menu(&button)
                .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_width(316.);
                    ui.add(
                        TextEdit::singleline(&mut self.local_query)
                            .desired_width(f32::INFINITY)
                            .hint_text("Search local LoRAs"),
                    );
                    let query = self.local_query.trim().to_lowercase();
                    let base = self.current_checkpoint();
                    let mut groups: [Vec<usize>; 4] = Default::default();
                    for (i, m) in self.models.iter().enumerate() {
                        if m.kind == Kind::Lora && m.path.is_some() && m.matches(&query) {
                            groups[fit(m, base) as usize].push(i);
                        }
                    }
                    enum Row {
                        Heading(&'static str),
                        Model(usize),
                    }
                    let mut rows = Vec::with_capacity(count + 4);
                    for (group, label) in [
                        (Fit::Match, "Made for this model type"),
                        (Fit::Related, "May work · results can vary"),
                        (
                            Fit::Unclear,
                            if base.is_some() {
                                "Compatibility unknown"
                            } else {
                                "Local LoRAs"
                            },
                        ),
                        (Fit::Mismatch, "Different base · review before use"),
                    ] {
                        let items = &groups[group as usize];
                        if !items.is_empty() {
                            rows.push(Row::Heading(label));
                            rows.extend(items.iter().copied().map(Row::Model));
                        }
                    }
                    if rows.is_empty() {
                        hint(ui, "No local LoRAs match this search.");
                        if ui.link("Show all local LoRAs").clicked() {
                            self.local_query.clear();
                        }
                        if ui.link("Search in Discover").clicked() {
                            self.search_all_loras();
                            ui.close();
                        }
                    }
                    let mut pick = None;
                    // Draw just the visible rows, including group headings.
                    ScrollArea::vertical()
                        .id_salt("local-loras")
                        .max_height(252.)
                        .show_rows(ui, 28., rows.len(), |ui, range| {
                            for row in &rows[range] {
                                match *row {
                                    Row::Heading(heading) => {
                                        ui.add_sized(
                                            [ui.available_width(), 28.],
                                            Label::new(
                                                RichText::new(heading)
                                                    .font(strong(12.))
                                                    .color(MUTED),
                                            ),
                                        );
                                    }
                                    Row::Model(i) => {
                                        let m = &self.models[i];
                                        let path = m.path.as_ref().unwrap();
                                        let stacked = self
                                            .s
                                            .gen_settings
                                            .loras
                                            .iter()
                                            .any(|l| l.path == *path);
                                        let label = if stacked { "In stack" } else { &m.family };
                                        let resp = ui.add_enabled(
                                            !stacked,
                                            Button::new(format!("{}   ·   {label}", m.name))
                                                .truncate()
                                                .min_size(vec2(ui.available_width(), 28.)),
                                        );
                                        let info = || {
                                            format!("{} · {}\n{}", m.name, m.family, path.display())
                                        };
                                        if resp
                                            .on_hover_text_at_pointer(info())
                                            .on_disabled_hover_text(info())
                                            .clicked()
                                        {
                                            pick = Some(i);
                                            ui.close();
                                        }
                                    }
                                }
                            }
                        });
                    if let Some(i) = pick {
                        self.use_model(&self.models[i].clone());
                    }
                    if ui.link("View in Library").clicked() {
                        self.browse_loras();
                        ui.close();
                    }
                });
        } else {
            hint(ui, "Optional · add a LoRA for style or detail.");
        }
        self.model_actions(ui, Kind::Lora);
    }
}

pub(super) fn prompt_field(
    ui: &mut Ui,
    id: &str,
    text: &mut String,
    rows: usize,
    cap: usize,
    placeholder: &str,
) -> Rect {
    let field = ui.make_persistent_id(id);
    let stroke = if ui.memory(|m| m.has_focus(field)) {
        ui.visuals().selection.stroke
    } else {
        ui.visuals().widgets.inactive.bg_stroke
    };
    Frame::new()
        .fill(ui.visuals().extreme_bg_color)
        .corner_radius(8)
        .stroke(stroke)
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            let line = ui.text_style_height(&TextStyle::Body);
            ScrollArea::vertical()
                .id_salt(("prompt-scroll", id))
                .max_height(line * cap as f32)
                .min_scrolled_height(line * rows as f32)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.add(
                        TextEdit::multiline(text)
                            .id(field)
                            .frame(false)
                            .desired_width(f32::INFINITY)
                            .desired_rows(rows)
                            .margin(Margin::ZERO)
                            .hint_text(placeholder),
                    );
                });
        })
        .response
        .rect
}

impl Studio {
    pub(super) fn readiness(&mut self, ui: &mut Ui) {
        let g = &self.s.gen_settings;
        let base = self.current_checkpoint();
        let mismatch = g.loras.iter().filter(|l| l.weight != 0.).any(|l| {
            self.models
                .iter()
                .find(|m| m.path.as_ref() == Some(&l.path))
                .is_none_or(|m| fit(m, base) != Fit::Match)
        });
        let amber = Color32::from_rgb(255, 192, 112);
        let (color,why,page)=if self.installing(false) || self.s.jobs.iter().any(|j|matches!(j.status,Status::Waiting|Status::Running) && matches!(&j.task,Task::Download(m) if m.kind==Kind::Checkpoint && g.model.as_os_str().is_empty())){
            (THEMES[0],"Preparing your image engine or model. Open Queue.",Page::Queue)
        }else if self.s.workers.renderer.as_os_str().is_empty() || self.missing(Slot::Renderer){
            (Color32::LIGHT_RED,"An image engine is needed. Open Setup.",Page::Setup)
        }else if g.model.as_os_str().is_empty()||self.missing(Slot::Model){
            (Color32::LIGHT_RED,"Add a base model. Click to open Welcome.",Page::Create)
        }else if self.checked(Slot::Renderer).is_none()||self.checked(Slot::Model).is_none(){
            (THEMES[0],"Checking files. Click to check again.",Page::Create)
        }else if self.anima_requirements().is_some_and(|missing| missing.contains(&true)) {
            (amber,"This Anima model needs extra files. Choose Set up Anima or select files in Separate weights.",Page::Create)
        }else if mismatch{
            (amber,"Some LoRAs may fail to load or change the image differently. Click to review.",Page::Create)
        }else if self.vram>0 && g.backend!="cpu" && g.vram_gb.saturating_mul(1024)>self.vram {
            (amber,"The VRAM budget exceeds detected free memory. Check VRAM under Sampling.",Page::Create)
        }else{
            (Color32::from_rgb(114,231,169),"Image engine and base file found. Click to check again.",Page::Create)
        };
        let (rect, response) = ui.allocate_exact_size(vec2(18., 21.), Sense::click());
        ui.painter()
            .circle_filled(rect.center(), 8., color.gamma_multiply(0.16));
        ui.painter().circle_filled(rect.center(), 4., color);
        if response
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(why)
            .clicked()
        {
            if page != Page::Create {
                self.s.page = page;
            } else if g.model.as_os_str().is_empty() || self.missing(Slot::Model) {
                self.open_welcome();
            } else if mismatch {
                self.ctx
                    .data_mut(|d| d.insert_temp(Id::new("review-stack"), true));
            } else {
                self.recheck(Slot::Renderer);
                self.recheck(Slot::Model);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn local(kind: Kind, name: &str, family: &str) -> Model {
        let mut model = Model::default();
        model.kind = kind;
        model.name = name.to_owned();
        model.family = family.to_owned();
        model.path = Some(format!("{name}.safetensors").into());
        model
    }

    #[test]
    fn only_the_chosen_pair_gets_a_trial() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        let base = local(Kind::Checkpoint, "Portrait", "Pony");
        let other = local(Kind::Checkpoint, "Landscape", "SDXL");
        let lora = local(Kind::Lora, "Clay", "SD 1.5");
        for (name, expected) in [
            ("Pony", Fit::Match),
            ("Illustrious", Fit::Related),
            ("Unknown", Fit::Unclear),
            ("SDXL", Fit::Related),
        ] {
            let m = local(Kind::Lora, "Test", name);
            assert!(fit(&m, Some(&base)) == expected);
            assert!(!app.needs_lora_review(&m, &base));
        }
        assert!(app.needs_lora_review(&lora, &base));
        app.lora_trials
            .insert(lora.path.clone().unwrap(), base.path.clone().unwrap());
        assert!(!app.needs_lora_review(&lora, &base));
        assert!(app.needs_lora_review(&lora, &other));
        app.save_state();
        drop(app);
        let app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        assert!(app.needs_lora_review(&lora, &base));
        Ok(())
    }

    #[test]
    fn unsure_and_related_pairs_queue_without_approval_and_mismatches_are_opt_in()
    -> anyhow::Result<()> {
        for family in ["Unknown", "SDXL", "SD 1.5"] {
            let dir = tempfile::tempdir()?;
            let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
            app.s.workers.renderer = "test".into();
            app.s.gen_settings.prompt = "Test canvas".into();
            let base = local(Kind::Checkpoint, "Canvas", "Pony");
            let adapter = local(Kind::Lora, "Ink", family);
            app.models = vec![base.clone(), adapter.clone()];
            app.use_model(&base);
            app.use_model(&adapter);
            app.submit();
            if family == "SD 1.5" {
                assert!(app.s.jobs.is_empty() && !app.failed);
                app.s.gen_settings.loras[0].weight = 0.;
                app.submit();
                assert_eq!(app.s.jobs.len(), 1);
                assert!(app.lora_trials.is_empty());
                app.s.jobs.clear();
                app.s.gen_settings.loras[0].weight = 1.;
                app.lora_trials
                    .insert(adapter.path.unwrap(), base.path.unwrap());
                app.submit();
            }
            assert_eq!(app.s.jobs.len(), 1, "{}", app.note);
        }
        Ok(())
    }
    #[test]
    fn anima_setup_click_only_queues_missing_files_once() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, dir.path().into(), Instant::now())?;
        let draw = |app: &mut Studio, click: Option<Pos2>| {
            let mut input = RawInput::default();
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
            ctx.run(input, |ctx| {
                CentralPanel::default().show(ctx, |ui| app.anima_setup(ui, [false, true]));
            })
            .shapes
            .into_iter()
            .find_map(|s| match s.shape {
                Shape::Text(t) if t.galley.text().contains("Set up Anima") => {
                    Some(t.pos + t.galley.size() / 2.)
                }
                _ => None,
            })
        };
        let pos = draw(&mut app, None).expect("offer");
        assert!(app.s.jobs.is_empty());
        draw(&mut app, Some(pos));
        assert!(draw(&mut app, None).is_none());
        assert_eq!(app.s.jobs.len(), 1);
        assert!(
            matches!(&app.s.jobs[0].task, Task::Weight(name) if name == "Anima · Qwen Image VAE")
        );
        assert!(app.s.detector.is_none());
        Ok(())
    }

    #[test]
    fn long_prompt_fields_grow_then_cap_independently() {
        let ctx = Context::default();
        setup(&ctx);
        let dimensions = |lines: usize| {
            let mut height = [0.; 2];
            let mut long = "Evening sky\n".repeat(lines);
            let mut negative = long.clone();
            let _ = ctx.run(Default::default(), |ctx| {
                CentralPanel::default().show(ctx, |ui| {
                    ui.set_width(270.);
                    height[0] = prompt_field(ui, "positive", &mut long, 4, 8, "Prompt").height();
                    height[1] =
                        prompt_field(ui, "negative", &mut negative, 2, 5, "Negative").height();
                });
            });
            assert_eq!(long.lines().count(), lines);
            assert_eq!(negative, long);
            height
        };
        let short = dimensions(1);
        let mid = dimensions(5);
        let full = dimensions(10);
        assert!(mid[0] > short[0] && mid[1] > short[1]);
        assert!(full[0] > mid[0] && full[1] == mid[1]);
        assert_eq!(full, dimensions(500));
    }

    #[test]
    fn choose_lora_lists_unknown_and_related_files_in_create() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, dir.path().into(), Instant::now())?;
        ctx.style_mut(|s| s.animation_time = 0.);
        let base = local(Kind::Checkpoint, "Test", "Illustrious");
        app.use_model(&base);
        app.models.push(base);
        app.models.push(local(Kind::Lora, "Watercolor", "SDXL"));
        app.models.push(local(Kind::Lora, "Inks", "Unknown"));
        app.models.push(local(Kind::Lora, "Sketch", "SD 1.5"));
        let mut frame = |click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(420., 600.))),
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
                CentralPanel::default().show(ctx, |ui| app.lora_picker(ui));
            });
            out.shapes
                .into_iter()
                .filter_map(|shape| match shape.shape {
                    Shape::Text(t) => {
                        Some((t.galley.text().to_owned(), t.pos + t.galley.size() / 2.))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let labels = frame(None);
        frame(Some(
            labels
                .iter()
                .find(|l| l.0.contains("Choose LoRA"))
                .unwrap()
                .1,
        ));
        frame(None);
        let labels = frame(None);
        assert!(
            labels.iter().any(|l| l.0.contains("Watercolor")),
            "{labels:?}"
        );
        assert!(labels.iter().any(|l| l.0.contains("Sketch")), "{labels:?}");
        let pos = labels.iter().find(|l| l.0.contains("Inks")).unwrap().1;
        frame(Some(pos));
        assert_eq!(app.s.gen_settings.loras.len(), 1);
        assert_eq!(
            app.s.gen_settings.loras[0].path,
            PathBuf::from("Inks.safetensors")
        );
        assert_eq!(app.s.page, Page::Create);
        Ok(())
    }
}
