//! Procedural map. The background particles are decorative; only catalog nodes can be selected.
use bop_not_slop::catalog::Model;
use eframe::egui::*;
use std::{f32::consts::TAU, time::Duration};

pub const THEMES: [Color32; 3] = [
    Color32::from_rgb(119, 205, 255),
    Color32::from_rgb(255, 152, 91),
    Color32::from_rgb(195, 149, 255),
];
pub const PANEL: Color32 = Color32::from_rgb(8, 14, 27);
pub const TEXT: Color32 = Color32::from_rgb(231, 240, 255);
pub const MUTED: Color32 = Color32::from_rgb(155, 174, 201);
pub const LINE: Color32 = Color32::from_rgb(37, 50, 73);
pub fn accent(theme: usize) -> Color32 {
    THEMES[theme.min(2)]
}
pub fn source(s: &str) -> Color32 {
    match s {
        "Civitai" => Color32::from_rgb(96, 222, 212),
        "Civitai.red" => Color32::from_rgb(255, 131, 158),
        "TensorHub" => THEMES[2],
        "Local" => Color32::from_rgb(253, 202, 134),
        _ => THEMES[0],
    }
}
#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(default)]
pub struct View {
    pub theme: usize,
    pub layout: usize,
    pub spread: f32,
    pub labels: bool,
    pub links: bool,
    pub trails: bool,
    pub animate: bool,
    pub reduced: bool,
    pub list: bool,
}
impl Default for View {
    fn default() -> Self {
        Self {
            theme: 0,
            layout: 0,
            spread: 70.,
            labels: true,
            links: true,
            trails: true,
            animate: true,
            reduced: false,
            list: false,
        }
    }
}

pub struct Sky {
    pub angle: f32,
    pub tilt: f32,
    pub zoom: f32,
    dust: Vec<[f32; 4]>,
    glow: TextureHandle,
    back: Vec<TextureHandle>,
}
fn noise(mut i: u32) -> f32 {
    i ^= i >> 16;
    i = i.wrapping_mul(0x7feb352d);
    i ^= i >> 15;
    i = i.wrapping_mul(0x846ca68b);
    i ^= i >> 16;
    (i >> 8) as f32 / 16777216.
}
fn additive(c: Color32, f: f32) -> Color32 {
    Color32::from_rgb_additive(
        (c.r() as f32 * f) as u8,
        (c.g() as f32 * f) as u8,
        (c.b() as f32 * f) as u8,
    )
}
fn texture(
    ctx: &Context,
    name: &str,
    width: usize,
    f: impl Fn(f32, f32) -> Color32,
) -> TextureHandle {
    let mut data = Vec::with_capacity(width * width);
    for y in 0..width {
        for x in 0..width {
            data.push(f(
                (x as f32 + 0.5) / width as f32 * 2. - 1.,
                (y as f32 + 0.5) / width as f32 * 2. - 1.,
            ))
        }
    }
    ctx.load_texture(
        name,
        ColorImage::new([width, width], data),
        TextureOptions::LINEAR,
    )
}
fn base(i: u32) -> [f32; 4] {
    let r = noise(i + 4).sqrt();
    let a = TAU * (i % 3) as f32 / 3. + r * 2.2 + 1.65 * noise(i + 2);
    [
        r * a.cos(),
        (noise(i + 12) + noise(i + 33) - 1.) * (0.21 + 0.19 * r),
        r * a.sin(),
        noise(i + 9),
    ]
}

impl Sky {
    pub fn new(ctx: &Context) -> Self {
        let glow = texture(ctx, "soft light", 64, |x, y| {
            let d = x * x + y * y;
            let v = (((-d * 11.).exp() * 0.35 + (-d * 75.).exp() * 0.7 + (-d * 4.).exp() * 0.09)
                * 255.) as u8;
            Color32::from_white_alpha(v)
        });
        let mut back = vec![];
        for (i, &tint) in THEMES.iter().enumerate() {
            back.push(texture(ctx, "night sky", 128, |x, y| {
                let a = (-3.35 * (x * x + y * y * 0.85)).exp();
                let b = (-6. * ((x - 0.44).powi(2) + (y + 0.45).powi(2))).exp() * 0.16;
                let c = additive(tint, a * 0.27);
                let b = additive(THEMES[if i == 2 { 0 } else { 2 }], b);
                Color32::from_rgb(4 + c.r() + b.r(), 9 + c.g() + b.g() / 2, 20 + c.b() + b.b())
            }));
        }
        Self {
            angle: 0.32,
            tilt: 0.37,
            zoom: 1.,
            dust: (0..1070).map(|i| base(i * 317)).collect(),
            glow,
            back,
        }
    }
    pub fn background(&self, ctx: &Context, theme: usize) {
        let p = ctx.layer_painter(LayerId::background());
        let rect = ctx.screen_rect();
        p.image(
            self.back[theme.min(2)].id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );
        for i in 1..385 {
            let at = rect.min + vec2(noise(i * 3) * rect.width(), noise(i * 7) * rect.height());
            p.circle_filled(
                at,
                0.35 + noise(i) * 0.5,
                additive(TEXT, noise(i * 5) * 0.54),
            );
        }
    }
    fn bloom(&self, p: &Painter, center: Pos2, r: f32, c: Color32) {
        p.image(
            self.glow.id(),
            Rect::from_center_size(center, Vec2::splat(2. * r)),
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            c,
        );
    }
    pub fn orbit(&self, p: &Painter, c: Pos2, r: f32, col: Color32, t: f32) {
        self.bloom(p, c, r * 2.4, additive(col, 0.27));
        for k in [-0.67f32, 0.67] {
            let point = |a: f32| {
                let v = vec2(a.cos(), a.sin() * 0.38) * r;
                c + vec2(k.cos() * v.x - k.sin() * v.y, k.sin() * v.x + k.cos() * v.y)
            };
            p.add(Shape::line(
                (0..=42).map(|i| point(i as f32 * TAU / 42.)).collect(),
                Stroke::new(1., additive(col, 0.7)),
            ));
            let o = point(t + 2.6 * k);
            self.bloom(p, o, r * 0.58, col);
            p.circle_filled(o, 1.8, TEXT);
        }
        p.circle_filled(c, 2.1, TEXT);
    }
    pub fn map(
        &mut self,
        ui: &mut Ui,
        view: &View,
        items: &[&Model],
        selected: &str,
    ) -> Option<String> {
        let rect = ui.available_rect_before_wrap();
        let painter = ui.painter().with_clip_rect(rect);
        let p = &painter;
        let action = ui.allocate_rect(rect, Sense::click_and_drag());
        let pointer = action.hover_pos();
        let dt = ui.input(|i| i.stable_dt.min(0.05));
        if action.dragged() {
            let d = action.drag_delta();
            self.angle += d.x * 0.006;
            self.tilt = (self.tilt + d.y * 0.004).clamp(-1.4, 1.4);
        } else if view.animate && !view.reduced && view.layout != 2 {
            self.angle += dt * 0.067;
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
        if pointer.is_some() {
            self.zoom =
                (self.zoom * (ui.input(|i| i.smooth_scroll_delta.y) * 0.002).exp()).clamp(0.35, 4.);
        }
        if action.double_clicked() {
            self.zoom = 1.;
            self.tilt = 0.37;
        }
        let r = (rect.width() * 0.46).min(rect.height() * 0.57) * self.zoom * view.spread / 70.;
        let center = rect.center()
            - vec2(
                0.,
                if items.is_empty() {
                    rect.height() * 0.078
                } else {
                    0.
                },
            );
        let tint = accent(view.theme);
        let (sn, cs) = self.angle.sin_cos();
        let (st, ct) = self.tilt.sin_cos();
        let project = |v: [f32; 4]| {
            let x = v[0] * cs + v[2] * sn;
            let z = v[2] * cs - v[0] * sn;
            let y = v[1] * ct + st * z;
            let depth = 1. / (1. - 0.185 * (z * ct - v[1] * st));
            center + vec2(x + 0.105 * y, y - 0.105 * x) * r * depth
        };
        if view.trails && (view.layout == 0 || items.is_empty()) {
            self.bloom(p, center, r * 1.38, additive(tint, 0.27));
            for j in 0..91 {
                let m = noise(j * 13 + 12) * 0.86 + 0.27;
                let slope = noise(j + 52) * 0.53 - 0.265;
                let ring = (0..=67)
                    .map(|i| {
                        let a = i as f32 * TAU / 67. + j as f32;
                        project([
                            m * a.cos(),
                            (a + j as f32).sin() * slope + (a * 2.).cos() * 0.054,
                            m * a.sin(),
                            0.,
                        ])
                    })
                    .collect();
                p.add(Shape::line(ring, Stroke::new(0.73, additive(tint, 0.13))));
            }
            for (i, v) in self.dust.iter().enumerate() {
                let pt = project(*v);
                if !rect.contains(pt) {
                    continue;
                }
                if i % 7 == 0 {
                    self.bloom(p, pt, r * 0.064, additive(tint, v[3] * 0.54));
                }
                if i % 13 == 0 {
                    self.bloom(p, pt, 10., additive(TEXT, 0.82));
                }
                p.circle_filled(pt, 0.3 + v[3] * 0.91, additive(TEXT, 0.38 + v[3] * 0.54));
            }
        }
        let motion = if view.reduced { 0.0 } else { 0.17 };
        let clusters =
            ui.ctx()
                .animate_bool_with_time(action.id.with("clusters"), view.layout == 1, motion);
        let timeline =
            ui.ctx()
                .animate_bool_with_time(action.id.with("timeline"), view.layout == 2, motion);
        let mut nodes = Vec::with_capacity(items.len().min(700));
        let mut hovered = None;
        let mut nearest = 17.;
        let mut last = std::collections::HashMap::<&str, Pos2>::new();
        for (i, &m) in items.iter().enumerate() {
            let current = m.id() == selected;
            if !current
                && ((view.layout != 2 && i >= 700)
                    || (view.layout == 2 && !i.is_multiple_of(items.len().div_ceil(700))))
            {
                continue;
            }
            let hash = m
                .id()
                .bytes()
                .fold(42u32, |a, x| a.wrapping_mul(16777619) ^ u32::from(x))
                % 100_000_000;
            let b = base(hash);
            let mut at = project(b);
            if clusters > 0. {
                let group = match m.source.as_str() {
                    "Local" => 0,
                    "Civitai" => 1,
                    "Civitai.red" => 2,
                    _ => 3,
                };
                let a = group as f32 * TAU / 4. + 0.77;
                let target =
                    center + vec2(a.cos() * 0.77 + b[0] * 0.38, a.sin() * 0.61 + b[2] * 0.35) * r;
                at = at.lerp(target, clusters);
            }
            if timeline > 0. {
                let frac = (i as f32 + 0.5) / items.len().max(1) as f32;
                let target = center + vec2(frac * 1.9 - 0.95, (b[1] + b[2] * 0.39) * 0.87) * r;
                at = at.lerp(target, timeline);
            }
            if view.links
                && !m.family.is_empty()
                && m.family != "Unknown"
                && let Some(from) = last.insert(&m.family, at)
            {
                p.line_segment([from, at], Stroke::new(0.8, additive(tint, 0.22)));
            }
            if let Some(x) = pointer {
                let d = x.distance(at);
                if d < nearest {
                    nearest = d;
                    hovered = Some(i);
                }
            }
            nodes.push((i, m, at, current));
        }
        let mut labels = vec![];
        let mut names = std::collections::HashSet::new();
        for (_, m, at, selected) in &nodes {
            let col = source(&m.source);
            self.bloom(
                p,
                *at,
                if *selected { 26. } else { 15. },
                additive(col, 0.88),
            );
            p.circle_filled(*at, if *selected { 4. } else { 2.25 }, TEXT);
        }
        nodes.sort_by_key(|(i, _, _, sel)| (!*sel, Some(*i) != hovered));
        for (i, m, at, current) in &nodes {
            let hi = *current || hovered == Some(*i);
            let col = source(&m.source);

            if hi {
                p.circle_stroke(*at, 10., Stroke::new(1.3, tint));
            }
            if !view.labels && !hi || labels.len() >= 10 {
                continue;
            }
            if !hi && names.contains(&m.name) {
                continue;
            }
            let text = short(&m.name, 21);
            let galley = p.layout_no_wrap(text, FontId::proportional(12.), TEXT);
            let size = galley.size() + vec2(31., 10.);
            let bubble = Rect::from_center_size(*at - vec2(0., 33.), size);
            if !rect.contains_rect(bubble)
                || labels
                    .iter()
                    .any(|l: &Rect| l.expand(9.).intersects(bubble))
            {
                continue;
            }
            names.insert(&m.name);
            labels.push(bubble);
            p.rect(
                bubble,
                15,
                PANEL,
                Stroke::new(1., if hi { tint } else { LINE }),
                StrokeKind::Inside,
            );
            p.circle_filled(bubble.left_center() + vec2(12., 0.), 2.8, col);
            p.galley(bubble.min + vec2(21., 5.), galley, TEXT);
        }
        if let Some(i) = hovered {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            if action.clicked() {
                return Some(items[i].id().into());
            }
        }
        None
    }
}
pub fn short(s: &str, n: usize) -> String {
    if s.chars().nth(n).is_none() {
        s.into()
    } else {
        format!(
            "{}…",
            s.chars().take(n.saturating_sub(1)).collect::<String>()
        )
    }
}
