//! BNO linework. A 24 point drawing space, clipped corners, tapered facets
//! and a small four point light echo the fox mark and the orbit in Create.
//! Keep paths independent of the font atlas. egui handles DPI and clipping.
use crate::sky::{MUTED, TEXT};
use eframe::egui::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Add,
    Import,
    Close,
    Check,
    Favorite,
    Heart,
    Folder,
    FolderAdd,
    External,
    Search,
    Download,
    Grid,
    List,
    Galaxy,
    Share,
    Settings,
    Left,
    Right,
    Up,
    Down,
    PanelLeft,
    PanelRight,
    Refresh,
    Image,
    Spark,
    Info,
    Copy,
    Stack,
    Cpu,
    Warning,
    Undo,
    Train,
    Face,
    Hand,
    Captions,
    Drives,
    Key,
    Swatch,
    Busy,
    Exclude,
    Approved,
    Edit,
    Document,
    Pencil,
    Wand,
    Trash,
}

type Point = (u8, u8);

impl Icon {
    pub fn paint(self, p: &Painter, center: Pos2, size: f32, color: Color32) {
        if !size.is_finite() || size <= 0. || !p.is_visible() {
            return;
        }
        let scale = size / 24.;
        let pt = |(x, y): Point| center + vec2(f32::from(x) - 12., f32::from(y) - 12.) * scale;
        let stroke = Stroke::new(1.8 * scale, color);
        let path = |points: &[Point]| {
            let start = pt(points[0]);
            let end = pt(points[points.len() - 1]);
            if points.len() == 2 {
                p.line_segment([start, end], stroke);
            } else if start == end {
                p.add(Shape::closed_line(
                    points[1..].iter().copied().map(pt).collect(),
                    stroke,
                ));
            } else {
                p.line(points.iter().copied().map(pt).collect(), stroke);
            }
            if start != end {
                for point in [start, end] {
                    p.circle_filled(point, stroke.width * 0.5, color);
                }
            }
        };
        let dot = |at: Point, r: f32| {
            p.circle_filled(pt(at), r * scale, color);
        };
        let circle = |at: Point, r: f32| {
            p.circle_stroke(pt(at), r * scale, stroke);
        };
        let tile = |x: u8, y: u8| {
            path(&[
                (x, y),
                (x + 7, y),
                (x + 7, y + 4),
                (x + 4, y + 7),
                (x, y + 7),
                (x, y),
            ]);
        };
        let frame = || path(&[(3, 4), (17, 4), (21, 8), (21, 20), (3, 20), (3, 4)]);
        match self {
            Self::Add => {
                path(&[(4, 12), (20, 12)]);
                path(&[(12, 4), (12, 20)]);
            }
            Self::Import | Self::Download => {
                path(&[(3, 15), (3, 20), (18, 20), (21, 17), (21, 15)]);
                if self == Self::Import {
                    path(&[(18, 3), (7, 14), (14, 14)]);
                    path(&[(7, 14), (7, 7)]);
                } else {
                    path(&[(12, 3), (12, 15)]);
                    path(&[(7, 10), (12, 15), (17, 10)]);
                }
            }
            Self::Close => {
                path(&[(5, 5), (19, 19)]);
                path(&[(5, 19), (19, 5)]);
            }
            Self::Check => path(&[(3, 12), (9, 18), (21, 5)]),
            Self::Favorite => path(&[
                (12, 2),
                (15, 8),
                (22, 10),
                (17, 15),
                (18, 22),
                (12, 18),
                (6, 22),
                (7, 15),
                (2, 10),
                (9, 8),
                (12, 2),
            ]),
            Self::Heart => path(&[
                (12, 21),
                (3, 12),
                (3, 7),
                (6, 4),
                (9, 4),
                (12, 7),
                (15, 4),
                (18, 4),
                (21, 7),
                (21, 12),
                (12, 21),
            ]),
            Self::Folder | Self::FolderAdd => {
                path(&[
                    (2, 5),
                    (9, 5),
                    (12, 8),
                    (22, 8),
                    (22, 16),
                    (18, 20),
                    (2, 20),
                    (2, 5),
                ]);
                if self == Self::FolderAdd {
                    path(&[(9, 14), (15, 14)]);
                    path(&[(12, 11), (12, 17)]);
                } else {
                    path(&[(2, 11), (8, 11), (11, 8)]);
                }
            }
            Self::External => {
                path(&[(10, 5), (4, 5), (4, 20), (16, 20), (19, 17), (19, 14)]);
                path(&[(10, 14), (20, 4), (13, 4)]);
                path(&[(20, 4), (20, 11)]);
            }
            Self::Search => {
                circle((10, 10), 7.);
                path(&[(15, 15), (21, 21)]);
                path(&[(7, 10), (9, 8)]);
            }
            Self::Grid => {
                tile(3, 3);
                tile(14, 3);
                tile(3, 14);
                tile(14, 14);
            }
            Self::List => {
                for y in [5, 12, 19] {
                    path(&[(3, y), (5, y)]);
                    path(&[(10, y), (if y == 19 { 17 } else { 21 }, y)]);
                }
            }
            Self::Galaxy => {
                circle((12, 12), 7.);
                let axis = emath::Rot2::from_angle(-0.55);
                p.add(Shape::closed_line(
                    (0..32)
                        .map(|i| {
                            let angle = i as f32 * std::f32::consts::TAU / 32.;
                            center + axis * vec2(11.5 * angle.cos(), 2.9 * angle.sin()) * scale
                        })
                        .collect(),
                    Stroke::new(scale * 1.5, color),
                ));
                dot((18, 4), 1.45);
            }
            Self::Share => {
                path(&[(6, 11), (15, 6)]);
                path(&[(6, 13), (15, 18)]);
                for point in [(4, 12), (18, 5), (18, 19)] {
                    circle(point, 2.5);
                }
            }
            Self::Settings => {
                for (x, y) in [(5, 8), (12, 16), (19, 10)] {
                    path(&[(x, 3), (x, y - 3)]);
                    path(&[(x, y + 3), (x, 21)]);
                    circle((x, y), 2.55);
                }
            }
            Self::Left => path(&[(15, 5), (8, 12), (15, 19)]),
            Self::Right => path(&[(9, 5), (16, 12), (9, 19)]),
            Self::Up => path(&[(5, 15), (12, 8), (19, 15)]),
            Self::Down => path(&[(5, 9), (12, 16), (19, 9)]),
            Self::PanelLeft | Self::PanelRight => {
                frame();
                let x = if self == Self::PanelLeft { 9 } else { 15 };
                path(&[(x, 4), (x, 20)]);
            }
            Self::Refresh => {
                path(&[(3, 12), (5, 7), (10, 4), (15, 4), (21, 9), (15, 9)]);
                path(&[(21, 9), (21, 3)]);
                path(&[(21, 12), (19, 17), (14, 20), (9, 20), (3, 15), (9, 15)]);
                path(&[(3, 15), (3, 21)]);
            }
            Self::Image => {
                frame();
                path(&[(3, 17), (9, 11), (14, 16), (17, 13), (21, 17)]);
                dot((14, 9), 1.55);
            }
            Self::Spark => path(&[
                (12, 2),
                (15, 9),
                (22, 12),
                (15, 15),
                (12, 22),
                (9, 15),
                (2, 12),
                (9, 9),
                (12, 2),
            ]),
            Self::Info => {
                circle((12, 12), 9.);
                path(&[(10, 11), (12, 11), (12, 17)]);
                dot((12, 7), 1.32);
            }
            Self::Copy => {
                path(&[(4, 15), (4, 3), (13, 3), (16, 6)]);
                path(&[(8, 8), (20, 8), (20, 18), (17, 21), (8, 21), (8, 8)]);
            }
            Self::Stack => {
                path(&[(2, 8), (12, 3), (22, 8), (12, 13), (2, 8)]);
                path(&[(3, 13), (12, 17), (21, 13)]);
                path(&[(3, 17), (12, 21), (21, 17)]);
            }
            Self::Cpu => {
                path(&[(5, 5), (16, 5), (19, 8), (19, 19), (5, 19), (5, 5)]);
                path(&[(9, 9), (15, 9), (15, 15), (9, 15), (9, 9)]);
                for n in [9, 15] {
                    path(&[(2, n), (5, n)]);
                    path(&[(19, n), (22, n)]);
                    path(&[(n, 2), (n, 5)]);
                    path(&[(n, 19), (n, 22)]);
                }
            }
            Self::Warning => {
                path(&[(12, 3), (22, 20), (2, 20), (12, 3)]);
                path(&[(12, 10), (12, 13)]);
                dot((12, 17), 1.2);
            }
            Self::Undo => {
                path(&[(8, 4), (3, 9), (8, 14)]);
                path(&[(3, 9), (16, 9), (20, 13), (20, 16), (17, 19), (11, 19)]);
            }
            Self::Train => {
                path(&[
                    (12, 2),
                    (21, 7),
                    (21, 17),
                    (12, 22),
                    (3, 17),
                    (3, 7),
                    (12, 2),
                ]);
                path(&[(3, 7), (12, 12), (21, 7)]);
                path(&[(12, 12), (12, 22)]);
                dot((12, 12), 2.3);
            }
            Self::Face => {
                path(&[(3, 9), (3, 4), (8, 4)]);
                path(&[(16, 4), (21, 4), (21, 9)]);
                path(&[(3, 15), (3, 20), (8, 20)]);
                path(&[(16, 20), (21, 20), (21, 15)]);
                circle((12, 10), 3.);
                path(&[(7, 17), (10, 14), (14, 14), (17, 17)]);
            }
            Self::Hand => {
                path(&[(7, 13), (7, 5), (10, 5), (10, 11)]);
                path(&[(10, 6), (10, 2), (13, 2), (13, 11)]);
                path(&[(13, 4), (16, 4), (16, 12)]);
                path(&[
                    (16, 7),
                    (19, 7),
                    (19, 17),
                    (15, 21),
                    (10, 21),
                    (3, 12),
                    (4, 10),
                    (7, 13),
                ]);
            }
            Self::Captions => {
                path(&[
                    (3, 4),
                    (18, 4),
                    (21, 7),
                    (21, 17),
                    (11, 17),
                    (6, 21),
                    (6, 17),
                    (3, 17),
                    (3, 4),
                ]);
                path(&[(7, 9), (17, 9)]);
                path(&[(7, 13), (13, 13)]);
            }
            Self::Drives => {
                path(&[(3, 4), (17, 4), (21, 8), (21, 20), (3, 20), (3, 4)]);
                path(&[(3, 12), (21, 12)]);
                path(&[(7, 8), (11, 8)]);
                path(&[(7, 16), (11, 16)]);
                dot((17, 16), 1.2);
            }
            Self::Key => {
                circle((15, 9), 6.);
                dot((16, 8), 1.3);
                path(&[
                    (10, 12),
                    (3, 19),
                    (3, 21),
                    (7, 21),
                    (7, 18),
                    (10, 18),
                    (13, 15),
                ]);
            }
            Self::Swatch => {
                path(&[(4, 4), (10, 4), (10, 19), (8, 21), (4, 21), (4, 4)]);
                path(&[(10, 11), (16, 5), (20, 9), (10, 19)]);
                path(&[(14, 15), (21, 15), (21, 21), (7, 21)]);
                dot((7, 17), 1.15);
            }
            Self::Busy => {
                path(&[
                    (5, 3),
                    (19, 3),
                    (19, 7),
                    (8, 17),
                    (8, 21),
                    (16, 21),
                    (16, 17),
                    (5, 7),
                    (5, 3),
                ]);
            }
            Self::Exclude => {
                circle((12, 12), 9.);
                path(&[(6, 18), (18, 6)]);
            }
            Self::Approved => {
                path(&[
                    (21, 12),
                    (19, 17),
                    (13, 21),
                    (7, 20),
                    (3, 15),
                    (3, 9),
                    (8, 4),
                    (14, 3),
                    (17, 4),
                ]);
                path(&[(8, 11), (12, 15), (21, 6)]);
            }
            Self::Edit | Self::Pencil => {
                path(&[(4, 15), (16, 3), (21, 8), (9, 20), (3, 21), (4, 15)]);
                path(&[(13, 6), (18, 11)]);
                if self == Self::Edit {
                    path(&[(14, 20), (21, 20)]);
                }
            }
            Self::Document => {
                path(&[(5, 3), (15, 3), (19, 7), (19, 21), (5, 21), (5, 3)]);
                path(&[(9, 10), (15, 10)]);
                path(&[(9, 15), (13, 15)]);
            }
            Self::Trash => {
                path(&[(3, 6), (21, 6)]);
                path(&[(9, 6), (10, 3), (14, 3), (15, 6)]);
                path(&[(5, 6), (6, 19), (8, 21), (16, 21), (18, 19), (19, 6)]);
                path(&[(10, 10), (10, 17)]);
                path(&[(14, 10), (14, 17)]);
            }
            Self::Wand => {
                path(&[(3, 18), (13, 8), (16, 11), (6, 21), (3, 18)]);
                path(&[(10, 11), (13, 14)]);
                path(&[(17, 2), (17, 6)]);
                path(&[(20, 8), (22, 8)]);
                path(&[(8, 4), (9, 6)]);
                dot((19, 16), 1.35);
            }
        }
    }
}

impl Icon {
    /// Named controls keep the native egui button's focus, keyboard navigation,
    /// disabled state and accessible label. Reserve a separate atom for the art.
    fn named(
        self,
        ui: &mut Ui,
        text: &str,
        tint: Color32,
        style: impl FnOnce(Button<'_>) -> Button<'_>,
    ) -> Response {
        let id = ui.next_auto_id();
        let content = (
            Atom::custom(id, Vec2::splat(16.)),
            RichText::new(text).size(13.).color(tint),
        );
        let out = style(Button::new(content)).atom_ui(ui);
        if let Some(rect) = out.rect(id) {
            self.paint(ui.painter(), rect.center(), rect.height(), tint);
        }
        out.response.on_hover_cursor(CursorIcon::PointingHand)
    }

    pub fn action(self, ui: &mut Ui, label: &str) -> Response {
        self.named(ui, label, TEXT, |b| b)
    }

    pub fn widget(self, label: &str) -> impl Widget + '_ {
        move |ui: &mut Ui| self.action(ui, label)
    }

    pub fn full(self, ui: &mut Ui, label: &str) -> Response {
        let width = ui.available_width();
        self.named(ui, label, TEXT, |b| b.min_size(vec2(width, 32.)))
    }

    pub fn pill(self, ui: &mut Ui, label: &str, selected: bool, accent: Color32) -> Response {
        self.named(ui, label, if selected { accent } else { TEXT }, |b| {
            let b = b.corner_radius(16).min_size(vec2(0., 31.));
            if selected {
                b.fill(accent.gamma_multiply(0.14))
                    .stroke(Stroke::new(1., accent.gamma_multiply(0.58)))
            } else {
                b
            }
        })
    }

    pub fn button(self, ui: &mut Ui, tooltip: &str) -> Response {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(28.), Sense::click());
        response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), tooltip));
        if ui.is_rect_visible(rect) {
            let v = ui.style().interact(&response);
            let hot = response.hovered() || response.has_focus();
            if hot {
                ui.painter()
                    .rect(rect, 8, v.weak_bg_fill, v.bg_stroke, StrokeKind::Inside);
            }
            self.paint(
                ui.painter(),
                rect.center(),
                16.,
                if hot { TEXT } else { MUTED },
            );
        }
        response
            .on_hover_text(tooltip)
            .on_hover_cursor(CursorIcon::PointingHand)
    }

    pub fn menu(self, ui: &mut Ui, label: &str, content: impl FnOnce(&mut Ui)) {
        let response = self.action(ui, label);
        Popup::menu(&response).show(content);
    }

    pub fn quiet(self, ui: &mut Ui, label: &str) -> Response {
        self.named(ui, label, MUTED, |b| b.frame(false))
    }
}

pub fn external_link(ui: &mut Ui, label: &str, url: &str) -> Response {
    let id = ui.next_auto_id();
    let ink = ui.visuals().hyperlink_color;
    let out = AtomLayout::new((
        RichText::new(label).color(ink),
        Atom::custom(id, Vec2::splat(14.)),
    ))
    .gap(6.)
    .sense(Sense::click())
    .show(ui);
    if let Some(rect) = out.rect(id) {
        Icon::External.paint(ui.painter(), rect.center(), rect.height(), ink);
    }
    let r = out.response.on_hover_cursor(CursorIcon::PointingHand);
    r.widget_info(|| WidgetInfo::labeled(WidgetType::Link, ui.is_enabled(), label));
    if r.has_focus() || r.hovered() {
        ui.painter()
            .hline(r.rect.x_range(), r.rect.bottom(), Stroke::new(1., ink));
    }
    if r.clicked() || r.clicked_with_open_in_background() {
        ui.ctx().open_url(OpenUrl {
            url: url.to_owned(),
            new_tab: r.clicked_with_open_in_background(),
        });
    }
    if ui.style().url_in_tooltip {
        r.on_hover_text(url)
    } else {
        r
    }
}

/// Shared arrow painters for egui's native popups and collapsible sections.
pub fn combo_arrow(ui: &Ui, rect: Rect, visuals: &style::WidgetVisuals, open: bool) {
    let glyph = if open { Icon::Up } else { Icon::Down };
    glyph.paint(
        ui.painter(),
        rect.center(),
        rect.height().min(18.),
        visuals.fg_stroke.color,
    );
}

pub fn disclosure(ui: &mut Ui, openness: f32, response: &Response) {
    let center = response.rect.center();
    let rot = emath::Rot2::from_angle(std::f32::consts::FRAC_PI_2 * openness);
    let ink = ui.style().interact(response).fg_stroke.color;
    ui.painter().line(
        vec![
            center + rot * vec2(-2., -4.),
            center + rot * vec2(2., 0.),
            center + rot * vec2(-2., 4.),
        ],
        Stroke::new(1.6, ink),
    );
}
