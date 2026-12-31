use super::*;

const GAP: f32 = 14.;
const FOOT: f32 = 72.;
pub(super) fn columns(width: f32) -> usize {
    (((width + GAP) / (207. + GAP)).floor() as usize).clamp(1, 10)
}

fn cover_uv(img: Vec2, rect: Rect) -> Rect {
    let scale = (rect.width() / img.x).max(rect.height() / img.y);
    let extent = rect.size() / (img * scale);
    Rect::from_center_size(pos2(0.5, 0.5), extent)
}

// A small, deterministic piece of line art for missing covers. It never
// masquerades as a generated sample or needs a network request.
fn artwork(p: &Painter, r: Rect, id: &str, kind: Kind) {
    let hash = id.as_bytes().iter().fold(2166136261u32, |h, &v| {
        (h ^ u32::from(v)).wrapping_mul(16777619)
    });
    let palettes = [
        ([19, 39, 65], [91, 214, 255]),
        ([41, 26, 71], [188, 143, 255]),
        ([22, 54, 59], [103, 239, 201]),
        ([59, 30, 52], [245, 136, 175]),
        ([46, 35, 65], [244, 183, 119]),
    ];
    let (bg, ink) = palettes[hash as usize % palettes.len()];
    let color = Color32::from_rgb(ink[0], ink[1], ink[2]);
    p.rect_filled(
        r,
        CornerRadius {
            nw: 15,
            ne: 15,
            sw: 0,
            se: 0,
        },
        Color32::from_rgb(bg[0], bg[1], bg[2]),
    );
    let center = r.center();
    let radius = r.height().min(r.width()) * 0.34;
    let n = 3. + (hash % 5) as f32;
    for j in 0..12 {
        let t = j as f32 / 12.;
        let points = (0..64)
            .map(|s| {
                let a = s as f32 * std::f32::consts::TAU / 64.;
                let d = radius
                    * (0.45 + 0.55 * t)
                    * (1. + 0.17 * (a * n + t * 5. + hash as u8 as f32).sin());
                let (sin, cos) = (a + t * 0.1).sin_cos();
                center + vec2(cos, sin) * d
            })
            .collect();
        p.add(Shape::closed_line(
            points,
            Stroke::new(1., color.gamma_multiply(0.2 + t * 0.6)),
        ));
    }
    if kind == Kind::Lora {
        Icon::Spark
    } else {
        Icon::Stack
    }
    .paint(p, center, 20., color);
}

fn count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

pub(super) fn loading(ui: &mut Ui, col: Color32, reduced: bool) {
    let n = columns(ui.available_width());
    let width = (ui.available_width() + GAP) / n as f32 - GAP;
    let h = (width * 0.86).min(244.) + FOOT;
    let wave = if reduced {
        0.
    } else {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(40));
        ui.input(|i| i.time as f32 * 2.4)
    };
    let r = ui.available_rect_before_wrap();
    for row in 0..(r.height() / (h + GAP)).ceil() as usize {
        for i in 0..n {
            let at = r.min + vec2(i as f32 * (width + GAP), row as f32 * (h + GAP));
            let rect = Rect::from_min_size(at, vec2(width, h));
            let p = ui.painter();
            p.rect(rect, 15, PANEL, Stroke::new(1., LINE), StrokeKind::Inside);
            let f = if reduced {
                0.09
            } else {
                0.09 + 0.035 * (wave - (row + i) as f32 * 0.45).sin()
            };
            p.rect_filled(
                Rect::from_min_size(at, vec2(width, h - FOOT)),
                CornerRadius {
                    nw: 15,
                    ne: 15,
                    ..Default::default()
                },
                col.gamma_multiply(f),
            );
            for (offset, w) in [(47., 0.68), (24., 0.4)] {
                p.rect_filled(
                    Rect::from_min_size(
                        rect.left_bottom() + vec2(15., -offset),
                        vec2(width * w, 8.),
                    ),
                    4,
                    LINE,
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Action {
    Open,
    Favorite,
    Add,
    Queue,
    Use,
}

fn clipped_title(p: &Painter, at: Pos2, width: f32, name: &str) {
    let mut job = epaint::text::LayoutJob::simple_singleline(short(name, 96), strong(15.), TEXT);
    job.wrap.max_width = width;
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    p.galley(at, p.layout_job(job), TEXT);
}

impl Studio {
    pub(super) fn grid(
        &mut self,
        ui: &mut Ui,
        indices: &[usize],
        cols: usize,
        focus: Option<usize>,
        versions: &std::collections::HashMap<usize, Vec<usize>>,
    ) {
        let spacing = ui.spacing().item_spacing.y;
        let w = (ui.available_width() + GAP - 8.) / (cols as f32) - GAP;
        let h = (w * 0.86).clamp(155., 244.) + FOOT;
        let mut scroll = ScrollArea::vertical()
            .auto_shrink(false)
            .id_salt(("bno-grid", self.s.page == Page::Library));
        if std::mem::take(&mut self.browser.scroll_top) {
            scroll = scroll.vertical_scroll_offset(0.);
        }
        if let Some(i) = focus {
            scroll = scroll.vertical_scroll_offset((i / cols) as f32 * (h + GAP));
        }
        let mut action = None;
        scroll.show_rows(
            ui,
            h + GAP - spacing,
            indices.len().div_ceil(cols),
            |ui, rows| {
                for row in rows {
                    let (line, _) = ui.allocate_exact_size(
                        vec2(ui.available_width(), h + GAP - spacing),
                        Sense::hover(),
                    );
                    for (j, &index) in indices.iter().skip(row * cols).take(cols).enumerate() {
                        let rect = Rect::from_min_size(
                            line.min + vec2(j as f32 * (w + GAP), 0.),
                            vec2(w, h),
                        );
                        if !ui.is_rect_visible(rect) {
                            continue;
                        }
                        // Clone only visible metadata, never image pixels or the full catalog.
                        let m = self.view_model(&self.models[index]);
                        let cover = if self.s.discovery.previews && !m.preview.is_empty() {
                            self.texture(None, Some(&m), 480)
                        } else {
                            None
                        };
                        let version_count = versions.get(&index).map_or(1, Vec::len);
                        // Show the version instead of repeating the same popularity count
                        // on consecutive cards. Only inspect neighbors of visible items.
                        let pos = row * cols + j;
                        let variants = !m.version.is_empty()
                            && [pos.wrapping_sub(1), pos + 1]
                                .into_iter()
                                .filter_map(|n| indices.get(n))
                                .any(|&n| {
                                    let other = &self.models[n];
                                    other.name == m.name
                                        && other.source == m.source
                                        && other.version != m.version
                                });
                        if let Some(event) =
                            self.model_card(ui, &m, rect, cover.as_ref(), variants, version_count)
                        {
                            action = Some((event, m));
                        }
                    }
                }
            },
        );
        if let Some((event, m)) = action {
            self.s.selected = m.id().to_owned();
            match event {
                Action::Open => {
                    self.right = true;
                }
                Action::Favorite => self.favorite(m.id()),
                Action::Queue => self.s.page = Page::Queue,
                Action::Add => self.add_model(&m),
                Action::Use => self.use_model(&m),
            }
        }
    }

    fn model_card(
        &self,
        ui: &mut Ui,
        m: &Model,
        r: Rect,
        cover: Option<&TextureHandle>,
        variants: bool,
        version_count: usize,
    ) -> Option<Action> {
        let id = ui.id().with(("model-card", m.id()));
        let selected = self.right && m.id() == self.s.selected;
        let main = ui
            .interact(r, id, Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        main.widget_info(|| {
            WidgetInfo::labeled(
                WidgetType::Button,
                true,
                if variants {
                    format!("{} · {} · {}", m.name, m.version, m.source)
                } else {
                    format!("{} · {}", m.name, m.source)
                },
            )
        });
        let mut action = main.clicked().then_some(Action::Open);
        let col = accent(self.s.view.theme);
        let p = ui.painter();
        let image = Rect::from_min_max(r.min, r.max - vec2(0., FOOT));
        let hot = main.hovered() || main.has_focus();
        p.rect_filled(
            r,
            15,
            if hot || selected {
                Color32::from_rgb(17, 29, 48)
            } else {
                PANEL
            },
        );
        if let Some(t) = cover {
            let uv = cover_uv(t.size_vec2(), image);
            Image::new(t)
                .uv(uv)
                .corner_radius(CornerRadius {
                    nw: 15,
                    ne: 15,
                    sw: 0,
                    se: 0,
                })
                .paint_at(ui, image);
        } else {
            artwork(p, image, m.id(), m.kind);
        }
        let black = Color32::from_rgba_unmultiplied(5, 10, 21, 215);
        let chip = match m.kind {
            Kind::Lora => "LoRA",
            Kind::Checkpoint => "Base",
            Kind::Other => "Model",
        };
        let type_label = p.layout_no_wrap(chip.into(), strong(12.), TEXT);
        let pill = Rect::from_min_size(r.min + vec2(10., 10.), type_label.size() + vec2(18., 8.));
        p.rect_filled(pill, 8, black);
        p.galley(pill.min + vec2(9., 4.), type_label, TEXT);
        if version_count > 1 || m.path.is_some() {
            let label = match (m.path.is_some(), version_count) {
                (true, 1) => "Installed".into(),
                (true, n) => format!("Installed · {n} versions"),
                (_, n) => format!("{n} versions"),
            };
            let color = if m.path.is_some() {
                Color32::from_rgb(113, 226, 184)
            } else {
                TEXT
            };
            let galley = p.layout_no_wrap(label, strong(11.), color);
            let badge = Rect::from_min_size(
                image.left_bottom() + vec2(10., -33.),
                galley.size() + vec2(16., 8.),
            );
            p.rect_filled(badge, 7, black);
            p.galley(badge.min + vec2(8., 4.), galley, color);
        }
        let ctr = r.right_top() + vec2(-25., 25.);
        let save = ui
            .interact(
                Rect::from_center_size(ctr, Vec2::splat(31.)),
                id.with("save"),
                Sense::click(),
            )
            .on_hover_cursor(CursorIcon::PointingHand);
        let saved = self.s.favorites.contains(m.id());
        save.widget_info(|| WidgetInfo::selected(WidgetType::Button, true, saved, "Favorite"));
        p.circle_filled(ctr, 15., if saved { col } else { black });
        Icon::Favorite.paint(
            p,
            ctr,
            17.,
            if saved {
                PANEL
            } else if save.hovered() || save.has_focus() {
                col
            } else {
                TEXT
            },
        );
        if save
            .on_hover_text(if saved {
                "Remove favorite"
            } else {
                "Save favorite"
            })
            .clicked()
        {
            action = Some(Action::Favorite);
        }
        let base = r.left_bottom() + vec2(13., -61.);
        clipped_title(p, base, r.width() - 26., &m.name);
        let subtitle = base + vec2(0., 35.);
        let src = source(&m.source);
        p.circle_filled(subtitle + vec2(3., 0.), 3., src);
        let source_rect = p.text(
            subtitle + vec2(12., 0.),
            Align2::LEFT_CENTER,
            &m.source,
            strong(12.),
            src,
        );
        let mut x = source_rect.right() + 12.;
        let (stat, amount) = if m.likes > 0 {
            (Icon::Heart, m.likes)
        } else {
            (Icon::Download, m.downloads)
        };
        if variants && x + 32. < r.right() - 48. {
            let mut job = epaint::text::LayoutJob::simple_singleline(
                short(&m.version, 64),
                FontId::proportional(12.),
                MUTED,
            );
            job.wrap.max_width = r.right() - 48. - x;
            job.wrap.max_rows = 1;
            job.wrap.break_anywhere = true;
            let text = p.layout_job(job);
            p.galley(pos2(x, subtitle.y - text.size().y * 0.5), text, MUTED);
        } else if amount > 0 && x + 56. < r.right() - 43. {
            stat.paint(p, pos2(x + 6., subtitle.y), 14., MUTED);
            x += 17.;
            p.text(
                pos2(x, subtitle.y),
                Align2::LEFT_CENTER,
                count(amount),
                FontId::proportional(12.),
                MUTED,
            );
        }
        let installed = m.path.is_some();
        let pending = self.pending_model(m);
        let linked = self.s.discovery.library.contains(m.id());
        let (icon, label, event) = if installed {
            let mismatch = m.kind == Kind::Lora
                && self
                    .models
                    .iter()
                    .find(|b| b.path.as_ref() == Some(&self.s.gen_settings.model))
                    .is_some_and(|b| m.compatible(b) == Some(false));
            if m.kind == Kind::Other {
                (Icon::Warning, "Inspect component", Action::Open)
            } else if mismatch {
                (Icon::Warning, "Review pairing in Create", Action::Use)
            } else {
                (Icon::Check, "Use in Create", Action::Use)
            }
        } else if pending {
            (Icon::Busy, "Open queue", Action::Queue)
        } else if m.installable() {
            (Icon::Download, "Review and install", Action::Open)
        } else if linked {
            (Icon::Stack, "Listing saved · Link a file", Action::Open)
        } else {
            (Icon::Add, "Add listing to Library", Action::Add)
        };
        let center = r.right_bottom() - vec2(27., 26.);
        let add = ui
            .interact(
                Rect::from_center_size(center, Vec2::splat(32.)),
                id.with("add"),
                Sense::click(),
            )
            .on_hover_cursor(CursorIcon::PointingHand);
        add.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, label));
        let ink = if installed {
            Color32::from_rgb(113, 226, 184)
        } else {
            col
        };
        let hovered = add.hovered() || add.has_focus();
        p.rect_filled(
            Rect::from_center_size(center, Vec2::splat(30.)),
            10,
            if hovered {
                ink
            } else {
                ink.gamma_multiply(0.14)
            },
        );
        icon.paint(p, center, 17., if hovered { PANEL } else { ink });
        if add.on_hover_text(label).clicked() {
            action = Some(event);
        }
        p.rect_stroke(
            r,
            15,
            Stroke::new(
                if selected { 1.8 } else { 1. },
                if selected || hot { col } else { LINE },
            ),
            StrokeKind::Inside,
        );
        if hot {
            main.on_hover_text(format!(
                "{}\n{}  ·  {}",
                short(&m.name, 120),
                m.family,
                short(&m.version, 45)
            ));
        }
        action
    }
}
