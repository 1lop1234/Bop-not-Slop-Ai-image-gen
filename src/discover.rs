use crate::{app::*, sky::*, ui::*};
use bop_not_slop::{
    catalog::{self, Kind, Model},
    runtime::Task,
};
use eframe::egui::*;

impl Studio {
    pub fn clear_filters(&mut self) {
        self.query.clear();
        self.saved = false;
        self.family = "All".into();
        self.kind = Kind::Other;
    }
    fn search(&mut self) {
        if self.pending > 0 {
            return;
        }
        self.serial += 1;
        self.say("");
        for (i, src) in ["Civitai", "Civitai.red"].into_iter().enumerate() {
            if !self.sources[i] {
                continue;
            }
            self.pending += 1;
            let (q, f, k, s) = (
                self.query.clone(),
                self.family.clone(),
                self.kind,
                self.serial,
            );
            let token = self.source_token(src);
            self.spawn(move || {
                Ok(Msg::Hits(
                    s,
                    src.into(),
                    catalog::search(src, &q, &f, k, token.as_deref()),
                ))
            });
        }
        if self.pending == 0 {
            self.error("Enable a Civitai source or use an external search link.");
        }
    }
    fn visible(&self) -> Vec<usize> {
        let q = self.query.trim().to_lowercase();
        let mut indices: Vec<_> = self
            .models
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                if self.s.page == Page::Library {
                    m.path.as_ref()?;
                } else if m.path.is_none()
                    && ![(0, "Civitai"), (1, "Civitai.red")]
                        .iter()
                        .any(|&(n, name)| {
                            self.sources[n]
                                && (m.source == name
                                    || m.alternates.iter().any(|a| a.source == name))
                        })
                {
                    return None;
                }
                ((self.kind == Kind::Other || self.kind == m.kind)
                    && (self.family == "All" || m.family == self.family)
                    && (!self.saved || self.s.favorites.contains(m.id()))
                    && m.matches(&q))
                .then_some(i)
            })
            .collect();
        if self.s.view.layout == 2 {
            indices.sort_by_key(|&i| &self.models[i].published);
        }
        indices
    }
    pub fn discover(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        let remote = self.s.page == Page::Discover;
        let wide = ctx.screen_rect().width() > 1100.;
        TopBottomPanel::top("find")
            .frame(Frame::new().inner_margin(Margin::symmetric(18, 7)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if pill(ui, "Filters", self.left, col).clicked() {
                        self.left = !self.left;
                    }
                    let field = ui.add(
                        TextEdit::singleline(&mut self.query)
                            .hint_text("Search models, @creators, #tags")
                            .margin(Margin::symmetric(13, 6))
                            .desired_width(if wide { 375. } else { 222. }),
                    );
                    if !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(Key::Slash)) {
                        field.request_focus();
                    }
                    if remote
                        && (pill(ui, "Search online", false, col).clicked()
                            || (field.lost_focus() && ctx.input(|i| i.key_pressed(Key::Enter))))
                    {
                        self.search();
                    }
                    if !self.query.is_empty() && ui.small_button("Clear").clicked() {
                        self.query.clear();
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if pill(ui, "View", self.right, col).clicked() {
                            self.right = !self.right;
                        }
                        if pill(ui, "List", self.s.view.list, col).clicked() {
                            self.s.view.list = true;
                        }
                        if pill(ui, "Map", !self.s.view.list, col).clicked() {
                            self.s.view.list = false;
                        }
                    });
                });
            });
        let indices = self.visible();
        if !indices
            .iter()
            .any(|&i| self.models[i].id() == self.s.selected)
            && let Some(&i) = indices.first()
        {
            self.s.selected = self.models[i].id().to_owned();
        }
        if !ctx.wants_keyboard_input() && !indices.is_empty() {
            let mut at = indices
                .iter()
                .position(|&i| self.models[i].id() == self.s.selected)
                .unwrap_or(0);
            if ctx.input(|i| i.key_pressed(Key::ArrowDown)) {
                at = (at + 1) % indices.len();
            }
            if ctx.input(|i| i.key_pressed(Key::ArrowUp)) {
                at = (at + indices.len() - 1) % indices.len();
            }
            self.s.selected = self.models[indices[at]].id().into();
        }
        if self.left {
            show_panel(ctx, true, if wide { 247. } else { 214. }, "filters", |ui| {
                if remote {
                    section(ui, "Sources");
                    for (i, name) in ["Civitai", "Civitai.red"].into_iter().enumerate() {
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(vec2(12., 14.), Sense::hover());
                            ui.painter().circle_filled(r.center(), 3.4, source(name));
                            ui.checkbox(&mut self.sources[i], name);
                        });
                    }
                    hint(ui, "Open search in browser");
                    for name in ["Tensor.Art", "TensorHub"] {
                        if let Ok(url) = catalog::search_url(name, &self.query) {
                            ui.hyperlink_to(format!("{name}  ↗"), url);
                        }
                    }
                    hint(ui, "Import downloaded files here.");
                    rule(ui);
                } else {
                    section(ui, "Local library");
                    hint(
                        ui,
                        "Add your existing Forge or LoRA directory. Files stay where they are.",
                    );
                    if primary(ui, "+   Add folder", col).clicked() {
                        self.pick(Pick::Folder);
                    }
                    rule(ui);
                }
                section(ui, "Base model");
                combo(ui, "family", &mut self.family, catalog::FAMILIES);
                section(ui, "Model type");
                ui.horizontal_wrapped(|ui| {
                    for (name, k) in [
                        ("All", Kind::Other),
                        ("LoRA", Kind::Lora),
                        ("Base", Kind::Checkpoint),
                    ] {
                        if pill(ui, name, self.kind == k, col).clicked() {
                            self.kind = k;
                        }
                    }
                });
                rule(ui);
                section(ui, "Collection");
                row(ui, "Visible", &indices.len().to_string());
                row(
                    ui,
                    "Installed",
                    &self
                        .models
                        .iter()
                        .filter(|m| m.path.is_some())
                        .count()
                        .to_string(),
                );
                ui.checkbox(
                    &mut self.saved,
                    format!("Saved only   {}", self.s.favorites.len()),
                );
                if ui.small_button("Reset filters").clicked() {
                    self.clear_filters();
                }
                rule(ui);
                if remote && full(ui, "+   Index local folder").clicked() {
                    self.pick(Pick::Folder);
                }
                if !indices.is_empty() {
                    section(ui, "In focus");
                    for &i in indices.iter().take(7) {
                        let m = &self.models[i];
                        if ui
                            .selectable_label(
                                self.s.selected == m.id(),
                                short(
                                    &format!("{}   {}", short(&m.name, 14), m.version),
                                    if wide { 24 } else { 18 },
                                ),
                            )
                            .on_hover_text(&m.name)
                            .clicked()
                        {
                            self.s.selected = m.id().into();
                        }
                    }
                }
            });
        }
        if self.right {
            show_panel(
                ctx,
                false,
                if wide { 287. } else { 243. },
                "details",
                |ui| {
                    let sel = indices.iter().find_map(|&i| {
                        let m = &self.models[i];
                        (m.id() == self.s.selected).then(|| m.clone())
                    });
                    if let Some(m) = sel {
                        self.details(ui, &m);
                    } else {
                        section(ui, "Get started");
                        title(ui, "Your model library");
                        hint(
                            ui,
                            "Already have models? Add a folder or drop a file onto this window.",
                        );
                        if full(ui, "Add a folder").clicked() {
                            self.pick(Pick::Folder);
                        }
                        hint(
                            ui,
                            "Starting fresh? Get the SDXS starter in Setup for quick drafts.",
                        );
                        if primary(ui, "Open setup", col).clicked() {
                            self.s.page = Page::Setup;
                        }
                    }
                    rule(ui);
                    section(ui, "Theme");
                    ui.horizontal_wrapped(|ui| {
                        for (i, label) in ["Ice", "Ember", "Iris"].iter().enumerate() {
                            if pill(ui, label, i == self.s.view.theme, THEMES[i]).clicked() {
                                self.s.view.theme = i;
                            }
                        }
                    });
                    rule(ui);
                    section(ui, "Layout");
                    ui.horizontal_wrapped(|ui| {
                        for (i, label) in ["Galaxy", "Clusters", "Timeline"].iter().enumerate() {
                            if pill(ui, label, i == self.s.view.layout, col).clicked() {
                                self.s.view.layout = i;
                                self.s.view.list = false;
                            }
                        }
                    });
                    hint(
                        ui,
                        match self.s.view.layout {
                            1 => "Grouped by primary source",
                            2 => "Oldest to newest, undated first",
                            _ => "Connections show shared base models",
                        },
                    );
                    ui.add(
                        Slider::new(&mut self.s.view.spread, 35.0..=115.)
                            .text("Spread")
                            .integer()
                            .suffix("%"),
                    );
                    rule(ui);
                    section(ui, "Display");
                    let view = &mut self.s.view;
                    let reduced = view.reduced;
                    switch(ui, "Labels", &mut view.labels, col, reduced);
                    switch(ui, "Connections", &mut view.links, col, reduced);
                    switch(ui, "Light trails", &mut view.trails, col, reduced);
                    switch(ui, "Auto rotate", &mut view.animate, col, reduced);
                    switch(ui, "Reduced motion", &mut view.reduced, col, reduced);
                },
            );
        }
        CentralPanel::default()
            .frame(Frame::new().inner_margin(7))
            .show(ctx, |ui| {
                if !indices.is_empty() && self.s.view.list {
                    card().show(ui, |ui| {
                        section(ui, "Model   /   Version");
                        ScrollArea::vertical().auto_shrink(false).show_rows(
                            ui,
                            55.,
                            indices.len(),
                            |ui, range| {
                                for n in range {
                                    let m = &self.models[indices[n]];
                                    let text = format!(
                                        "{}    ·    {}\n{}    /    {}    /    {}",
                                        short(&m.name, 32),
                                        short(&m.version, 17),
                                        m.source,
                                        m.family,
                                        bytes(m.bytes)
                                    );
                                    if ui
                                        .add_sized(
                                            [ui.available_width(), 53.],
                                            Button::new(text)
                                                .selected(m.id() == self.s.selected)
                                                .truncate(),
                                        )
                                        .clicked()
                                    {
                                        self.s.selected = m.id().into();
                                        self.right = true;
                                    }
                                }
                            },
                        );
                    });
                } else {
                    let area = ui.available_rect_before_wrap();
                    let items: Vec<_> = indices.iter().map(|&i| &self.models[i]).collect();
                    if let Some(id) = self.sky.map(ui, &self.s.view, &items, &self.s.selected) {
                        self.s.selected = id;
                        self.right = true;
                    }
                    if items.is_empty() {
                        let at = pos2(area.center().x, area.top() + area.height() * 0.75);
                        let title = if !self.models.is_empty() {
                            "No matching models"
                        } else if remote {
                            "Explore your first models"
                        } else {
                            "Bring your models into view"
                        };
                        ui.painter()
                            .text(at, Align2::CENTER_CENTER, title, strong(21.), TEXT);
                        let size = vec2(189., 38.);
                        let rect = Rect::from_center_size(at + vec2(0., 43.), size);
                        let label = if remote {
                            "Browse online"
                        } else {
                            "Choose a folder"
                        };
                        if ui
                            .put(
                                rect,
                                Button::new(RichText::new(label).font(strong(14.)).color(PANEL))
                                    .fill(col)
                                    .corner_radius(19),
                            )
                            .clicked()
                        {
                            if remote {
                                self.search()
                            } else {
                                self.pick(Pick::Folder);
                            }
                        }
                    } else {
                        let help = if items.len() > 700 {
                            "Map shows 700 results   ·   List shows all"
                        } else {
                            "Drag to orbit    ·    Scroll to zoom    ·    Double click to reset"
                        };
                        ui.painter().text(
                            area.center_bottom() - vec2(0., 17.),
                            Align2::CENTER_BOTTOM,
                            help,
                            FontId::proportional(12.),
                            MUTED,
                        );
                    }
                }
            });
    }
    fn details(&mut self, ui: &mut Ui, m: &Model) {
        let col = accent(self.s.view.theme);
        let saved = self.s.favorites.contains(m.id());
        ui.horizontal(|ui| {
            section(
                ui,
                if m.kind == Kind::Lora {
                    "Selected LoRA"
                } else {
                    "Selected model"
                },
            );
            if ui
                .small_button(if saved { "Saved" } else { "Save" })
                .clicked()
            {
                if saved {
                    self.s.favorites.remove(m.id());
                } else {
                    self.s.favorites.insert(m.id().into());
                }
            }
        });
        title(ui, &short(&m.name, 62));
        if !m.creator.is_empty() {
            hint(ui, format!("by {}", m.creator));
        }
        if !m.preview.is_empty() {
            ui.checkbox(&mut self.preview, "Load online previews");
            if self.preview
                && let Some(t) = self.texture(None, Some(m), 480)
            {
                picture(ui, &t, vec2(ui.available_width(), 133.));
            }
        }
        row(ui, "Source", &m.source);
        row(ui, "Base", &m.family);
        if !m.version.is_empty() {
            row(ui, "Version", &m.version);
        }
        if !m.triggers.is_empty() {
            hint(
                ui,
                format!("Trigger words   {}", short(&m.triggers.join(", "), 110)),
            );
        }
        if !m.url.is_empty() {
            ui.hyperlink_to("Model page & terms  ↗", &m.url);
        }
        if !m.alternates.is_empty() {
            for a in &m.alternates {
                ui.hyperlink_to(format!("Also on {}  ↗", a.source), &a.url);
            }
        }
        if !m.license.is_empty() {
            hint(ui, short(&m.license, 240));
        }
        let base = self
            .models
            .iter()
            .find(|b| b.path.as_ref() == Some(&self.s.gen_settings.model));
        let mismatch = m.kind == Kind::Lora && base.is_some_and(|b| m.compatible(b) == Some(false));
        if mismatch {
            ui.colored_label(Color32::LIGHT_RED, "Choose a compatible base in Create.");
        }
        if let Some(p) = &m.path {
            hint(ui, format!("Installed   ·   {}", bytes(m.bytes)));
            ui.add(Label::new(RichText::new(filename(p)).size(12.)).truncate())
                .on_hover_text(p.display().to_string());
            if !mismatch && primary(ui, "Use in Create", col).clicked() {
                self.use_model(m);
            }
        } else if m.installable() {
            let pending = self.s.jobs.iter().any(|j| {
                matches!(
                    j.status,
                    bop_not_slop::runtime::Status::Running | bop_not_slop::runtime::Status::Waiting
                ) && matches!(&j.task,Task::Download(other) if other.id()==m.id())
            });
            if pending {
                hint(ui, "Installing  ·  View in Queue");
            } else if primary(ui, &format!("Install   ·   {}", bytes(m.bytes)), col).clicked() {
                self.enqueue(Task::Download(Box::new(m.clone())));
            }
        } else {
            hint(ui, "Direct install unavailable for this version.");
        }
    }
}
