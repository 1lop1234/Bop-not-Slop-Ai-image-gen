//! One browser for provider feeds, local weights and saved provider listings.
mod feed;
mod filters;
mod grid;
mod search;
#[cfg(test)]
mod search_interaction;
#[cfg(test)]
mod tests;
use crate::{
    app::*,
    icons::{Icon, external_link},
    sky::*,
    ui::*,
};
use bop_not_slop::{
    catalog::{self, Kind, Model, SOURCES},
    runtime::{Status, Task},
};
use eframe::egui::*;
use feed::Order;
pub use feed::{Browser, Discovery};

fn view_button(ui: &mut Ui, icon: Icon, name: &str, active: bool, col: Color32) -> bool {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(32.), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(WidgetType::SelectableLabel, true, active, name));
    if active || resp.hovered() || resp.has_focus() {
        ui.painter().rect(
            r,
            9,
            col.gamma_multiply(0.12),
            Stroke::new(
                1.,
                if active {
                    col.gamma_multiply(0.6)
                } else {
                    LINE
                },
            ),
            StrokeKind::Inside,
        );
    }
    icon.paint(
        ui.painter(),
        r.center(),
        19.,
        if active { col } else { TEXT },
    );
    resp.on_hover_text(name)
        .on_hover_cursor(CursorIcon::PointingHand)
        .clicked()
}

fn source_tab(ui: &mut Ui, name: &str, active: bool, color: Color32) -> Response {
    let text = ui.painter().layout_no_wrap(
        name.to_owned(),
        strong(13.),
        if active { TEXT } else { MUTED },
    );
    let (r, response) = ui.allocate_exact_size(vec2(text.size().x + 20., 32.), Sense::click());
    response.widget_info(|| WidgetInfo::selected(WidgetType::SelectableLabel, true, active, name));
    let p = ui.painter();
    if active || response.hovered() || response.has_focus() {
        p.line_segment([r.left_bottom(), r.right_bottom()], Stroke::new(2., color));
    }
    p.circle_filled(r.left_center() + vec2(5., 0.), 3., color);
    p.galley(r.left_center() + vec2(14., -text.size().y / 2.), text, TEXT);
    response.on_hover_cursor(CursorIcon::PointingHand)
}

impl Studio {
    fn toolbar(&mut self, ctx: &Context, remote: bool, wide: bool, col: Color32) {
        let old_scope = (self.browser.source, self.local_search());
        TopBottomPanel::top("find")
            .frame(Frame::new().inner_margin(Margin::symmetric(20, 9)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = if wide { 9. } else { 5. };
                    let caption = if remote { "Discover" } else { "Library" };
                    ui.label(RichText::new(caption).font(strong(if wide { 24. } else { 20. })));
                    ui.add_space(if wide { 14. } else { 4. });
                    let field = ui.add(
                        TextEdit::singleline(&mut self.query)
                            .hint_text(if wide {
                                "Search models, @creators, #tags"
                            } else {
                                "Search models"
                            })
                            .margin(Margin::symmetric(12, 7))
                            .desired_width(if wide { 328. } else { 175. }),
                    );
                    if !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(Key::Slash)) {
                        field.request_focus();
                    }
                    if field.changed() {
                        self.defer_search();
                    }
                    let submit = field.lost_focus()
                        && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
                    if !self.query.is_empty() && Icon::Close.button(ui, "Clear search").clicked() {
                        self.query.clear();
                        self.defer_search();
                    }
                    let search = remote && Icon::Search.button(ui, if self.local_search() { "Apply local filters" } else { "Search enabled platforms" }).clicked();
                    if submit || search {
                        self.commit_search(true);
                    } else {
                        self.poll_search();
                    }
                    if remote {
                        if self.waiting_for_search() {
                            Icon::Busy.button(ui, "Filtering saved results. Search online after a one second pause, or press Enter now.");
                        } else if self.fetching_matches() {
                            Icon::Busy.button(ui, "Searching enabled platforms…");
                        } else if !self.local_search() && Icon::Refresh.button(ui, "Refresh listings").clicked() {
                            self.refresh_feed();
                        }
                    } else if Icon::FolderAdd.action(ui, "Add folder").clicked() {
                        self.pick(Pick::Folder);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let grid = self.s.discovery.grid && !self.s.view.list;
                        let map = !self.s.discovery.grid && !self.s.view.list;
                        if view_button(ui, Icon::PanelRight, "Details", self.right, col) {
                            self.right = !self.right;
                        }
                        if view_button(ui, Icon::List, "List", self.s.view.list, col) {
                            self.s.view.list = true;
                            self.s.discovery.grid = false;
                        }
                        if view_button(ui, Icon::Galaxy, "Galaxy", map, col) {
                            self.s.view.list = false;
                            self.s.discovery.grid = false;
                        }
                        if view_button(ui, Icon::Grid, "Grid", grid, col) {
                            self.s.view.list = false;
                            self.s.discovery.grid = true;
                        }
                        ui.separator();
                        if view_button(ui, Icon::Favorite, "Favorites", self.saved, col) {
                            self.saved = !self.saved;
                            self.browser.scroll_top = true;
                        }
                        if Icon::Settings.pill(ui, "Filters", self.left, col).clicked() {
                            self.left = !self.left;
                        }
                    });
                });
                {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = if wide { 18. } else { 10. };
                        if source_tab(
                            ui,
                            "All",
                            self.browser.source.is_none() && !self.browser.refine.local,
                            col,
                        )
                        .clicked()
                        {
                            self.browser.source = None;
                            self.browser.refine.local = false;
                            self.browser.scroll_top = true;
                        }
                        if !remote
                            && source_tab(ui, "Local", self.browser.refine.local, source("Local"))
                                .on_hover_text("Imported files without a provider")
                                .clicked()
                        {
                            self.browser.source = None;
                            self.browser.refine.local = true;
                            self.browser.scroll_top = true;
                        }
                        for (i, name) in SOURCES.into_iter().enumerate() {
                            let enabled = !remote || self.s.discovery.enabled[i];
                            let tab = source_tab(
                                ui,
                                name,
                                self.browser.source == Some(i),
                                if enabled { source(name) } else { LINE },
                            );
                            let tip = if !enabled {
                                format!("Enable {name} in Filters")
                            } else if !remote {
                                format!("Show library entries from {name}")
                            } else if self.browser.loading[i] {
                                format!("Refreshing {name}…")
                            } else if let Some(error) = &self.browser.errors[i] {
                                format!("{name} · {error}")
                            } else {
                                format!("Show {name}")
                            };
                            if tab.on_hover_text(tip).clicked() {
                                if !enabled {
                                    self.left = true;
                                } else {
                                    self.browser.refine.local = false;
                                    self.browser.source = Some(i);
                                    self.browser.scroll_top = true;
                                }
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let current = match self.browser.order {
                                Order::Popular => {
                                    if !remote {
                                        "Library order"
                                    } else if self.query.trim().is_empty() {
                                        "Popular"
                                    } else {
                                        "Relevance"
                                    }
                                }
                                Order::Recent => "Newest",
                                Order::Likes => "Most liked",
                                Order::Downloads => "Downloads",
                                Order::Cached => "All cached",
                            };
                            ComboBox::from_id_salt("discover-order")
                                .icon(crate::icons::combo_arrow)
                                .width(129.)
                                .selected_text(current)
                                .show_ui(ui, |ui| {
                                    for (o, label) in [
                                        (
                                            Order::Popular,
                                            if !remote {
                                                "Library order"
                                            } else if self.query.trim().is_empty() {
                                                "Popular"
                                            } else {
                                                "Relevance"
                                            },
                                        ),
                                        (Order::Recent, "Newest"),
                                        (Order::Likes, "Most liked"),
                                        (Order::Downloads, "Downloads"),
                                        (Order::Cached, "All cached"),
                                    ] {
                                        if !remote && o == Order::Cached {
                                            continue;
                                        }
                                        if ui
                                            .selectable_value(&mut self.browser.order, o, label)
                                            .changed()
                                        {
                                            self.browser.scroll_top = true;
                                        }
                                    }
                                });
                            if remote
                                && self.browser.errors.iter().any(Option::is_some)
                                && Icon::Warning
                                    .button(
                                        ui,
                                        "Some platforms are unavailable. See Filters for details.",
                                    )
                                    .clicked()
                            {
                                self.left = true;
                            }
                        });
                    });
                }
                if old_scope != (self.browser.source, self.local_search()) && !self.local_search() {
                    self.defer_search();
                }
                self.active_filters(ui, col);
            });
    }
    fn filters(&mut self, ui: &mut Ui, remote: bool, col: Color32, n: usize) {
        ui.horizontal(|ui| {
            title(ui, "Filters");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if Icon::Close.button(ui, "Close filters").clicked() {
                    self.left = false;
                }
            });
        });
        let previous = (
            self.kind,
            self.family.clone(),
            self.s.discovery.enabled,
            self.local_search(),
        );
        section(ui, "Model type");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            for (label, kind) in [
                ("All", Kind::Other),
                ("LoRA", Kind::Lora),
                ("Base", Kind::Checkpoint),
            ] {
                if pill(ui, label, self.kind == kind, col).clicked() {
                    self.kind = kind;
                    if kind == Kind::Checkpoint {
                        self.browser.refine.compatible = false;
                    }
                    self.browser.scroll_top = true;
                }
            }
        });
        section(ui, "Base model");
        let before = self.family.clone();
        combo(ui, "family", &mut self.family, catalog::FAMILIES);
        self.browser.scroll_top |= before != self.family;
        self.refinements(ui, remote, col);
        if remote {
            rule(ui);
            section(ui, "Platforms");
            for (i, name) in SOURCES.into_iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut self.s.discovery.enabled[i], name)
                        .changed()
                    {
                        if self.browser.source == Some(i) {
                            self.browser.source = None;
                        }
                        self.browser.scroll_top = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Ok(link) = catalog::search_url(name, &self.query) {
                            external_link(ui, "Open", &link)
                                .on_hover_text(format!("Search on {name}"));
                        }
                        if let Some(issue) = &self.browser.errors[i] {
                            Icon::Warning.button(ui, issue);
                        }
                    });
                });
            }
            let mut idle = self.s.discovery.search_on_pause();
            if ui.checkbox(&mut idle, "Search after a pause")
                .on_hover_text("Send Discover searches to enabled platforms after one second. Turn off to search online only with Enter or Search.").changed() {
                self.s.discovery.idle_search = Some(idle);
                self.defer_search();
            }
            if ui.checkbox(&mut self.s.discovery.automatic,"Refresh automatically")
                .on_hover_text("Refresh popular models on opening Discover when listings are older than six hours.").changed() {
                self.s.discovery.idle_search = Some(idle);
            }
            if !self.local_search() && Icon::Refresh.full(ui, "Refresh").clicked() {
                self.refresh_feed();
            }
        }
        ui.checkbox(&mut self.s.discovery.previews,"Online previews").on_hover_text("Load provider-rated safe covers for visible models. Thumbnails are cached locally.");
        rule(ui);
        row(ui, "Visible", &n.to_string());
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
            format!("Favorites only   {}", self.s.favorites.len()),
        );
        if Icon::Undo.full(ui, "Reset filters").clicked() {
            self.clear_filters();
        }
        if remote
            && previous
                != (
                    self.kind,
                    self.family.clone(),
                    self.s.discovery.enabled,
                    self.local_search(),
                )
        {
            self.defer_search();
        }
        if Icon::FolderAdd.full(ui, "Add model folder").clicked() {
            self.pick(Pick::Folder);
        }
    }

    pub fn discover(&mut self, ctx: &Context) {
        let col = accent(self.s.view.theme);
        let remote = self.s.page == Page::Discover;
        let wide = ctx.screen_rect().width() > 1100.;
        self.toolbar(ctx, remote, wide, col);
        let (indices, versions) = self.grouped(self.visible());
        if !indices
            .iter()
            .any(|&i| self.models[i].id() == self.s.selected)
            && let Some(&i) = indices.first()
        {
            self.s.selected = self.models[i].id().to_owned();
        }
        if self.left {
            show_panel(ctx, true, if wide { 249. } else { 227. }, "filters", |ui| {
                self.filters(ui, remote, col, indices.len())
            });
        }
        if self.right {
            show_panel(
                ctx,
                false,
                if wide { 307. } else { 252. },
                "details",
                |ui| {
                    if let Some(&i) = indices
                        .iter()
                        .find(|&&i| self.models[i].id() == self.s.selected)
                    {
                        let mut m = self.view_model(&self.models[i]);
                        if let Some(row) = versions.get(&i) {
                            let recommended = row.iter().copied().find(|&ix| {
                                self.view_model(&self.models[ix]).installable()
                                    || self.models[ix].path.is_some()
                            });
                            ComboBox::from_id_salt("model-versions")
                                .icon(crate::icons::combo_arrow)
                                .width(ui.available_width())
                                .selected_text(format!(
                                    "{} versions · {}",
                                    row.len(),
                                    short(&m.version, 17)
                                ))
                                .show_ui(ui, |ui| {
                                    for &ix in row {
                                        let v = self.view_model(&self.models[ix]);
                                        let tag = if v.path.is_some() {
                                            " · Installed"
                                        } else if recommended == Some(ix) {
                                            " · Suggested"
                                        } else {
                                            ""
                                        };
                                        let label = format!(
                                            "{} · {}{}",
                                            short(&v.version, 22),
                                            v.family,
                                            tag
                                        );
                                        if ui
                                            .selectable_label(m.id() == v.id(), label)
                                            .on_hover_text(format!(
                                                "{} · {}\n{}",
                                                v.version,
                                                bytes(v.bytes),
                                                v.license
                                            ))
                                            .clicked()
                                        {
                                            self.s.selected = v.id().to_owned();
                                            m = v;
                                        }
                                    }
                                });
                        }
                        self.details(ui, &m);
                    } else {
                        ui.horizontal(|ui| {
                            title(ui, "Get started");
                            if Icon::Close.button(ui, "Close details").clicked() {
                                self.right = false;
                            }
                        });
                        if Icon::FolderAdd.full(ui, "Add a folder").clicked() {
                            self.pick(Pick::Folder);
                        }
                        if Icon::Settings.full(ui, "Open setup").clicked() {
                            self.s.page = Page::Setup;
                        }
                    }
                    rule(ui);
                    self.map_options(ui, col);
                },
            );
        }
        CentralPanel::default()
            .frame(Frame::new().inner_margin(Margin::symmetric(19, 7)))
            .show(ctx, |ui| {
                let map = !self.s.discovery.grid && !self.s.view.list;
                let cols = if map || self.s.view.list {
                    1
                } else {
                    grid::columns(ui.available_width())
                };
                let mut focus = None;
                if !ctx.wants_keyboard_input() && !indices.is_empty() {
                    let at = indices
                        .iter()
                        .position(|&i| self.models[i].id() == self.s.selected)
                        .unwrap_or(0);
                    let n = indices.len();
                    let jump = ctx.input(|i| {
                        if i.key_pressed(Key::ArrowDown) {
                            Some((at + cols).min(n - 1))
                        } else if i.key_pressed(Key::ArrowUp) {
                            Some(at.saturating_sub(cols))
                        } else if i.key_pressed(Key::ArrowLeft) {
                            Some(at.saturating_sub(1))
                        } else if i.key_pressed(Key::ArrowRight) {
                            Some((at + 1).min(n - 1))
                        } else {
                            None
                        }
                    });
                    if let Some(next) = jump {
                        self.s.selected = self.models[indices[next]].id().into();
                        focus = Some(next);
                    }
                    if ctx.input(|i| i.key_pressed(Key::Enter)) {
                        self.right = true;
                    }
                    if ctx.input(|i| i.key_pressed(Key::Escape)) {
                        self.right = false;
                    }
                }
                if remote && self.waiting_for_search() {
                    ui.label(
                        RichText::new(if indices.is_empty() {
                            "Searching shortly  ·  Enter to search now"
                        } else {
                            "Local matches  ·  Enter to search now"
                        })
                        .size(12.)
                        .color(MUTED),
                    );
                } else if self.fetching_matches() {
                    ui.label(RichText::new("Searching platforms…").size(12.).color(col));
                }
                if map
                    && !(remote
                        && indices.is_empty()
                        && (self.waiting_for_search() || self.fetching_matches()))
                {
                    self.map_view(ui, &indices, remote, col);
                } else if indices.is_empty() {
                    self.empty_view(ui, remote, col);
                } else if self.s.view.list {
                    self.list_view(ui, &indices, focus);
                } else {
                    self.grid(ui, &indices, cols, focus, &versions);
                }
            });
    }

    fn map_options(&mut self, ui: &mut Ui, col: Color32) {
        section(ui, "Theme");
        ui.horizontal_wrapped(|ui| {
            for (i, label) in ["Ice", "Ember", "Iris"].iter().enumerate() {
                if pill(ui, label, i == self.s.view.theme, THEMES[i]).clicked() {
                    self.s.view.theme = i;
                }
            }
        });
        if self.s.discovery.grid || self.s.view.list {
            return;
        }
        section(ui, "Layout");
        ui.horizontal_wrapped(|ui| {
            for (i, label) in ["Galaxy", "Clusters", "Timeline"].iter().enumerate() {
                if pill(ui, label, i == self.s.view.layout, col).clicked() {
                    self.s.view.layout = i;
                }
            }
        });
        ui.add(
            Slider::new(&mut self.s.view.spread, 35.0..=115.)
                .text("Spread")
                .integer()
                .suffix("%"),
        );
        let view = &mut self.s.view;
        let reduced = view.reduced;
        switch(ui, "Labels", &mut view.labels, col, reduced);
        switch(ui, "Connections", &mut view.links, col, reduced);
        switch(ui, "Light trails", &mut view.trails, col, reduced);
        switch(ui, "Auto rotate", &mut view.animate, col, reduced);
        switch(ui, "Reduced motion", &mut view.reduced, col, reduced);
    }

    fn list_view(&mut self, ui: &mut Ui, indices: &[usize], focus: Option<usize>) {
        let mut scroll = ScrollArea::vertical()
            .id_salt("models-list")
            .auto_shrink(false);
        if std::mem::take(&mut self.browser.scroll_top) {
            scroll = scroll.vertical_scroll_offset(0.);
        }
        if let Some(index) = focus {
            scroll = scroll
                .vertical_scroll_offset((index as f32 * 63. - ui.available_height() * 0.4).max(0.));
        }
        scroll.show_rows(ui, 55., indices.len(), |ui, range| {
            for i in range {
                let m = self.view_model(&self.models[indices[i]]);
                let text = format!(
                    "{}   {}\n{}    /    {}    /    {}",
                    short(&m.name, 32),
                    short(&m.version, 17),
                    m.source,
                    m.family,
                    if m.bytes == 0 {
                        "Listing".into()
                    } else {
                        bytes(m.bytes)
                    }
                );
                let local = self.s.page == Page::Library && m.path.is_some();
                let (row, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 54.), Sense::hover());
                let mut body = row;
                if local {
                    let width = if row.width() < 340. { 146. } else { 200. };
                    let actions = Rect::from_center_size(
                        row.right_center() - vec2(width / 2., 0.),
                        vec2(width, 32.),
                    );
                    body.max.x = actions.left() - 8.;
                    if let Some(action) = self.library_buttons(ui, &m, actions) {
                        self.act_on_model(action, &m);
                    }
                }
                if ui
                    .place(
                        body,
                        Button::new(text)
                            .selected(m.id() == self.s.selected)
                            .truncate(),
                    )
                    .clicked()
                {
                    self.act_on_model(grid::Action::Open, &m);
                }
            }
        });
    }

    fn map_view(&mut self, ui: &mut Ui, indices: &[usize], remote: bool, col: Color32) {
        let area = ui.available_rect_before_wrap();
        let items: Vec<_> = indices.iter().map(|&i| &self.models[i]).collect();
        if let Some(id) = self.sky.map(ui, &self.s.view, &items, &self.s.selected) {
            self.s.selected = id;
            self.right = true;
        }
        if items.is_empty() {
            let r = Rect::from_center_size(
                area.center() + vec2(0., area.height() * 0.26),
                vec2(172., 38.),
            );
            if ui
                .put(
                    r,
                    Button::new(
                        RichText::new(if remote {
                            "Refresh popular"
                        } else {
                            "Choose a folder"
                        })
                        .font(strong(14.))
                        .color(PANEL),
                    )
                    .fill(col)
                    .corner_radius(19),
                )
                .clicked()
            {
                if remote {
                    self.clear_filters();
                    self.refresh_feed();
                } else {
                    self.pick(Pick::Folder);
                }
            }
        } else if items.len() > 700 {
            ui.painter().text(
                area.center_bottom() - vec2(0., 17.),
                Align2::CENTER_BOTTOM,
                "Showing 700 models",
                FontId::proportional(12.),
                MUTED,
            );
        }
    }

    fn empty_view(&mut self, ui: &mut Ui, remote: bool, col: Color32) {
        if self.waiting_for_search() {
            return;
        }
        let loading = self.fetching_matches();
        if loading {
            grid::loading(ui, col, self.s.view.reduced);
            return;
        }
        let filtered = self.saved
            || self.browser.refine.active()
            || self.browser.refine.local
            || self.browser.source.is_some()
            || !self.query.trim().is_empty()
            || self.family != "All"
            || self.kind != Kind::Other;
        ui.add_space((ui.available_height() * 0.28).max(15.));
        ui.vertical_centered(|ui| {
            let (r, _) = ui.allocate_exact_size(vec2(64., 60.), Sense::hover());
            if remote { Icon::Galaxy } else { Icon::Folder }.paint(
                ui.painter(),
                r.center(),
                44.,
                col,
            );
            title(
                ui,
                if remote
                    && !self.local_search()
                    && self.current_listing()
                    && self.browser.errors.iter().enumerate().any(|(i, e)| {
                        e.is_some()
                            && self.s.discovery.enabled[i]
                            && self.browser.source.is_none_or(|s| s == i)
                    })
                {
                    "Some platforms couldn’t be searched"
                } else if remote && filtered && (self.local_search() || !self.current_listing()) {
                    "No local matches"
                } else if filtered {
                    "No matches"
                } else if remote {
                    "Explore popular models"
                } else {
                    "Your collection"
                },
            );
            if (self.browser.refine.compatible || self.family != "All")
                && ui
                    .button("Show all families")
                    .on_hover_text(
                        "Keep the search and tags. Include uncertain and different model families.",
                    )
                    .clicked()
            {
                self.show_all_families();
            }
            if filtered && Icon::Undo.action(ui, "Reset filters").clicked() {
                self.clear_filters();
            }
            if remote {
                let any_enabled = self.s.discovery.enabled.iter().any(|&v| v);
                if !any_enabled {
                    if Icon::Settings.action(ui, "Enable platforms").clicked() {
                        self.left = true;
                    }
                } else if !self.local_search()
                    && Icon::Refresh
                        .action(
                            ui,
                            if filtered {
                                "Search online"
                            } else {
                                "Refresh listings"
                            },
                        )
                        .clicked()
                {
                    self.commit_search(true);
                }
                if let Some(idx) = self.browser.source
                    && let Ok(url) = catalog::search_url(SOURCES[idx], &self.query)
                {
                    external_link(ui, &format!("Search on {}", SOURCES[idx]), &url);
                }
            } else if Icon::Spark
                .action(ui, "Discover models")
                .on_hover_text("Open Discover directly from the top bar anytime.")
                .clicked()
            {
                self.clear_filters();
                self.s.page = Page::Discover;
            }
            if Icon::FolderAdd.action(ui, "Add a folder").clicked() {
                self.pick(Pick::Folder);
            }
            if Icon::Import.action(ui, "Import weights").clicked() {
                self.pick(Pick::File);
            }
        });
    }

    fn show_all_families(&mut self) {
        self.browser.refine.compatible = false;
        self.family = "All".into();
        if !self.local_search() {
            self.commit_search(true);
        }
    }
    fn pending_model(&self, m: &Model) -> bool {
        self.s.jobs.iter().any(|job| {
            matches!(job.status, Status::Waiting | Status::Running)
                && matches!(&job.task,Task::Download(other) if other.id()==m.id())
        })
    }
    pub(crate) fn add_model(&mut self, m: &Model) {
        if m.path.is_some() || self.pending_model(m) {
            return;
        }
        if m.installable() {
            self.enqueue(Task::Download(Box::new(m.clone())));
        } else if catalog::valid_model_url(&m.source, &m.url)
            && self.s.discovery.library.insert(m.id().to_owned())
        {
            self.save_state();
            self.say("Listing added to Library. Link the model file to use it in Create.");
        }
    }
    fn favorite(&mut self, id: &str) {
        if !self.s.favorites.remove(id) {
            self.s.favorites.insert(id.to_owned());
        }
        self.mark_changed();
    }
    fn details(&mut self, ui: &mut Ui, m: &Model) {
        let col = accent(self.s.view.theme);
        ui.horizontal(|ui| {
            section(
                ui,
                match m.kind {
                    Kind::Lora => "LoRA",
                    Kind::Checkpoint => "Checkpoint",
                    _ => "Model",
                },
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if Icon::Close.button(ui, "Close details").clicked() {
                    self.right = false;
                }
                if view_button(
                    ui,
                    Icon::Favorite,
                    "Favorite",
                    self.s.favorites.contains(m.id()),
                    col,
                ) {
                    self.favorite(m.id());
                }
            });
        });
        title(ui, &short(&m.name, 62));
        let variant = if m.version.is_empty() || m.version == m.name {
            m.family.clone()
        } else {
            format!("{}  ·  {}", m.family, m.version)
        };
        if !variant.is_empty() {
            ui.add(Label::new(RichText::new(&variant).size(12.).color(MUTED)).truncate())
                .on_hover_text(&variant);
        }
        if !m.creator.is_empty()
            && ui
                .link(format!("@{}", short(&m.creator, 32)))
                .on_hover_text(format!("Filter by {}", m.creator))
                .clicked()
        {
            self.browser.refine.creator = if self.browser.refine.creator == m.creator {
                String::new()
            } else {
                m.creator.clone()
            };
            self.defer_search();
        }
        if self.s.discovery.previews
            && !m.preview.is_empty()
            && let Some(t) = self.texture(None, Some(m), 480)
        {
            picture(ui, &t, vec2(ui.available_width(), 140.));
        }
        if m.kind == Kind::Lora
            && let Some(base) = self.current_checkpoint()
        {
            let (label, color) = match m.compatible(base) {
                Some(true) => ("Made for this model type", col),
                Some(false) => (
                    "Different base · may fail to load",
                    Color32::from_rgb(255, 196, 107),
                ),
                None if m.compatible(m).is_some() && base.compatible(base).is_some() => {
                    ("May work · results can vary", MUTED)
                }
                None => ("Compatibility unknown", MUTED),
            };
            ui.label(RichText::new(label).size(12.).color(color))
                .on_hover_text(format!(
                    "Create uses {} · {}. Family labels are hints.",
                    base.name, base.family
                ));
        }
        let has_link = catalog::valid_model_url(&m.source, &m.url);
        if has_link {
            external_link(ui, &format!("{} · Terms", m.source), &m.url);
        }
        if let Some(path) = &m.path {
            let mismatch = m.kind == Kind::Lora
                && self
                    .models
                    .iter()
                    .find(|b| b.path.as_ref() == Some(&self.s.gen_settings.model))
                    .is_some_and(|b| m.compatible(b) == Some(false));
            if m.kind == Kind::Other {
                hint(ui, "Component or unknown model type");
            } else if primary(ui, "Use in Create", col)
                .on_hover_text(if mismatch {
                    "Review this pairing in Create before generating."
                } else {
                    "Open this model in Create"
                })
                .clicked()
            {
                self.use_model(m);
            }
            ui.add(Label::new(RichText::new(filename(path)).size(12.)).truncate())
                .on_hover_text(path.display().to_string());
            if self.s.page == Page::Library
                && Icon::Trash
                    .full(ui, "Delete model file")
                    .on_hover_text("Review the file and confirm before deleting.")
                    .clicked()
            {
                self.request_model_removal(m);
            }
        } else if self.pending_model(m) {
            if Icon::Busy.full(ui, "View download").clicked() {
                self.s.page = Page::Queue;
            }
        } else if m.installable() {
            if primary(ui, &format!("Install   ·   {}", bytes(m.bytes)), col)
                .on_hover_text("Download, verify and add weights to Library.")
                .clicked()
            {
                self.add_model(m);
            }
        } else if has_link {
            if !self.s.discovery.library.contains(m.id()) {
                if primary(ui, "Add listing to Library", col)
                    .on_hover_text("Save the model page without downloading weights.")
                    .clicked()
                {
                    self.add_model(m);
                }
            } else if Icon::Close
                .full(ui, "Remove listing")
                .on_hover_text("Remove saved listing")
                .clicked()
            {
                self.s.discovery.library.remove(m.id());
                self.mark_changed();
            }
            if Icon::Import.full(ui,"Link model file").on_hover_text("Choose an authorized SafeTensors file. BNO checks the provider hash before linking.").clicked(){self.pick(Pick::Match(Box::new(m.clone())));}
            hint(ui, "Weights require provider access.");
        }
        self.detail_tags(ui, m, col);
        rule(ui);
        row(ui, "Source", &m.source);
        if m.bytes > 0 {
            row(ui, "File", &bytes(m.bytes));
        }
        if m.downloads > 0 {
            row(ui, "Downloads", &m.downloads.to_string());
        }
        if m.likes > 0 {
            row(ui, "Likes", &m.likes.to_string());
        }
        if !m.triggers.is_empty() {
            ui.horizontal(|ui| {
                section(ui, "Trigger words");
                if Icon::Copy.button(ui, "Copy trigger words").clicked() {
                    ui.ctx().copy_text(m.triggers.join(", "));
                }
            });
            hint(ui, short(&m.triggers.join(", "), 120));
        }
        for a in &m.alternates {
            if catalog::valid_model_url(&a.source, &a.url) {
                external_link(ui, &format!("Also on {}", a.source), &a.url);
            }
        }
        if !m.license.is_empty() {
            hint(ui, short(&m.license, 240));
        }
    }
}
