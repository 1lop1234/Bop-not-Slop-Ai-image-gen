//! Procedural map. The background particles are decorative; only catalog nodes can be selected.
use bop_not_slop::catalog::Model;
use eframe::egui::*;
use std::f32::consts::TAU;

/// A screen can get several egui layout passes in the same frame. Sample
/// elapsed time once so text reflow cannot advance the animation twice.
#[derive(Clone, Copy, Default)]
struct OrbitClock {
    frame: Option<u64>,
    phase: f32,
}

impl OrbitClock {
    fn sample(&mut self, frame: u64, dt: f32, speed: f32) -> f32 {
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            // Avoid jumping across the orbit after a stall or app switch.
            self.phase = (self.phase + speed * dt.clamp(0., 1. / 24.)).rem_euclid(TAU);
        }
        self.phase
    }
}

fn motion_active(ui: &Ui) -> bool {
    ui.is_visible() && ui.input(|i| i.focused && i.viewport().minimized != Some(true))
}

pub(crate) fn orbit_phase(ui: &Ui, id: &'static str, speed: f32, reduced: bool) -> f32 {
    if reduced {
        return 0.;
    }
    let dt = if motion_active(ui) {
        // eframe presents on vsync. Never let job polling or mouse events
        // determine when the next visible animation frame gets requested.
        ui.ctx().request_repaint();
        ui.input(|i| i.stable_dt)
    } else {
        0.
    };
    let frame = ui.ctx().cumulative_frame_nr();
    ui.data_mut(|d| {
        d.get_temp_mut_or_default::<OrbitClock>(Id::new(id))
            .sample(frame, dt, speed)
    })
}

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

/// Angular velocity in radians per second. Spin eases back to one revolution
/// every five minutes. Pitch settles faster so the disk stays easy to inspect.
const DRIFT: f32 = TAU / 300.;
const MAX_TILT: f32 = 1.4;
const DRAG_SCALE: Vec2 = vec2(0.006, 0.004);

struct Galaxy {
    angle: f32,
    tilt: f32,
    zoom: f32,
    velocity: Vec2,
    frame: Option<u64>,
}

impl Default for Galaxy {
    fn default() -> Self {
        Self {
            angle: 0.32,
            tilt: 0.37,
            zoom: 1.,
            velocity: vec2(DRIFT, 0.),
            frame: None,
        }
    }
}

impl Galaxy {
    fn turn(&mut self, delta: Vec2) {
        self.angle = (self.angle + delta.x).rem_euclid(TAU);
        self.tilt = (self.tilt + delta.y).clamp(-MAX_TILT, MAX_TILT);
        if self.tilt.abs() == MAX_TILT && self.tilt * self.velocity.y > 0. {
            self.velocity.y = 0.;
        }
    }

    fn release(&mut self, points_per_second: Vec2) {
        // egui averages pointer samples over time and clears them at press.
        // Cap fast flicks so even a high DPI mouse cannot fling the map away.
        self.velocity = (points_per_second * DRAG_SCALE).clamp(vec2(-2.5, -1.3), vec2(2.5, 1.3));
    }

    fn coast(&mut self, dt: f32) {
        // Integrate exponential drag exactly, including displacement. This
        // gives the same stopping distance at 30 Hz as at 144 Hz.
        let dt = dt.clamp(0., 1. / 24.);
        let step = |v: &mut f32, target: f32, tau: f32| {
            let change = (*v - target) * -(-dt / tau).exp_m1();
            *v -= change;
            target * dt + change * tau
        };
        let dx = step(&mut self.velocity.x, DRIFT, 0.38);
        let dy = step(&mut self.velocity.y, 0., 0.24);
        self.turn(vec2(dx, dy));
    }

    fn interact(&mut self, ui: &Ui, action: &Response, view: &View) {
        let frame = ui.ctx().cumulative_frame_nr();
        let previous = self.frame.replace(frame);
        if previous == Some(frame) {
            return;
        }
        let (dt, elapsed) = ui.input(|i| (i.stable_dt, i.unstable_dt));
        if !motion_active(ui) {
            self.velocity = Vec2::ZERO;
            return;
        }
        if action.double_clicked() {
            *self = Self {
                frame: Some(frame),
                ..Default::default()
            };
        } else if action.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            self.zoom = (self.zoom * (scroll * 0.002).exp()).clamp(0.35, 4.);
        }
        // Cluster and timeline projections have their own fixed orientations.
        if view.layout != 0 {
            self.velocity = Vec2::ZERO;
            return;
        }
        let auto = view.animate && !view.reduced;
        let held = action.is_pointer_button_down_on() || action.dragged();
        let resumed = previous.is_some_and(|last| frame != last.wrapping_add(1)) || elapsed > 0.2;
        if !auto || held || resumed {
            self.velocity = Vec2::ZERO;
        }
        if action.dragged() {
            self.turn(action.drag_delta() * DRAG_SCALE);
        } else if action.drag_stopped() {
            // drag_delta() is zero on release, even when the final event moved.
            let (delta, velocity) = ui.input(|i| (i.pointer.delta(), i.pointer.velocity()));
            if auto && !resumed {
                self.release(velocity);
            }
            self.turn(delta * DRAG_SCALE);
        } else if auto && !held && !resumed {
            self.coast(dt);
        }
        if auto && !held {
            ui.ctx().request_repaint();
        }
    }
}

// Trail geometry is immutable. Defer the trigonometry until the first visible
// galaxy and perform only the camera projection on subsequent frames.
static RINGS: std::sync::LazyLock<Vec<[[f32; 4]; 68]>> = std::sync::LazyLock::new(|| {
    (0..91)
        .map(|j| {
            let m = noise(j * 13 + 12) * 0.86 + 0.27;
            let slope = noise(j + 52) * 0.53 - 0.265;
            std::array::from_fn(|i| {
                let a = i as f32 * TAU / 67. + j as f32;
                [
                    m * a.cos(),
                    (a + j as f32).sin() * slope + (a * 2.).cos() * 0.054,
                    m * a.sin(),
                    0.,
                ]
            })
        })
        .collect()
});

pub struct Sky {
    galaxy: Galaxy,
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
            galaxy: Galaxy::default(),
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
    pub fn orbit(&self, ui: &Ui, c: Pos2, r: f32, col: Color32, reduced: bool) {
        if !ui.is_rect_visible(Rect::from_center_size(c, Vec2::splat(2. * r))) {
            return;
        }
        let p = ui.painter();
        let t = orbit_phase(ui, "bno.atom", 1., reduced);
        self.bloom(p, c, r * 2.4, additive(col, 0.27));
        for k in [-0.67f32, 0.67] {
            let (sin, cos) = k.sin_cos();
            let point = |a: f32| {
                let (y, x) = a.sin_cos();
                let v = vec2(x, y * 0.38) * r;
                c + vec2(cos * v.x - sin * v.y, sin * v.x + cos * v.y)
            };
            p.add(Shape::closed_line(
                (0..64).map(|i| point(i as f32 * TAU / 64.)).collect(),
                Stroke::new(1., additive(col, 0.7)),
            ));
            let angle = t + 2.6 * k;
            if !reduced {
                // Analytic trail offsets preserve the same arc at any refresh rate.
                for i in 1..=10 {
                    let weight = 1. - i as f32 / 11.;
                    p.circle_filled(
                        point(angle - i as f32 * 0.024),
                        0.6 + weight,
                        additive(col, weight * 0.58),
                    );
                }
            }
            let o = point(angle);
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
        self.galaxy.interact(ui, &action, view);
        let pointer = if action.dragged() && view.layout == 0 {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            None
        } else {
            action.hover_pos()
        };
        let r =
            (rect.width() * 0.46).min(rect.height() * 0.57) * self.galaxy.zoom * view.spread / 70.;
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
        let (sn, cs) = self.galaxy.angle.sin_cos();
        let (st, ct) = self.galaxy.tilt.sin_cos();
        let project = |v: [f32; 4]| {
            let x = v[0] * cs + v[2] * sn;
            let z = v[2] * cs - v[0] * sn;
            let y = v[1] * ct + st * z;
            let depth = 1. / (1. - 0.185 * (z * ct - v[1] * st));
            center + vec2(x + 0.105 * y, y - 0.105 * x) * r * depth
        };
        if view.trails && (view.layout == 0 || items.is_empty()) {
            self.bloom(p, center, r * 1.38, additive(tint, 0.27));
            for points in RINGS.iter() {
                let ring = points.iter().copied().map(project).collect();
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
                    "Tensor.Art" => 3,
                    _ => 4,
                };
                let a = group as f32 * TAU / 5. + 0.77;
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

#[cfg(test)]
mod motion_tests {
    use super::*;

    #[test]
    fn galaxy_coasts_the_same_distance_at_different_refresh_rates() {
        for hz in [30, 60, 90, 144] {
            let mut camera = Galaxy::default();
            let start = vec2(camera.angle, camera.tilt);
            camera.release(vec2(230., -140.));
            let initial = camera.velocity;
            for _ in 0..hz * 4 {
                camera.coast(1. / hz as f32);
            }
            let horizontal = DRIFT * 4. + (initial.x - DRIFT) * 0.38 * (1. - (-4_f32 / 0.38).exp());
            let vertical = initial.y * 0.24 * (1. - (-4_f32 / 0.24).exp());
            assert!((camera.angle - start.x - horizontal).abs() < 0.00003);
            assert!((camera.tilt - start.y - vertical).abs() < 0.00003);
            assert!((camera.velocity.x - DRIFT).abs() < 0.0001);
            assert!(camera.velocity.y.abs() < 0.0001);
        }
    }

    #[test]
    fn galaxy_bounds_flicks_and_cancels_outward_pitch_at_the_limit() {
        let mut camera = Galaxy::default();
        camera.release(vec2(-8000., 9000.));
        assert_eq!(camera.velocity, vec2(-2.5, 1.3));
        camera.turn(vec2(-0.5, 2.));
        assert!((0.0..TAU).contains(&camera.angle));
        assert_eq!(camera.tilt, MAX_TILT);
        assert_eq!(camera.velocity.y, 0.);
        let before = camera.angle;
        camera.coast(2.);
        assert!((before - camera.angle).abs() < 0.11);
        for _ in 0..240 {
            camera.coast(1. / 60.);
        }
        assert!(camera.velocity.x > 0. && camera.velocity.x <= DRIFT);
    }

    #[test]
    fn galaxy_tracks_grab_throw_pause_and_reduced_motion() {
        let ctx = Context::default();
        let mut camera = Galaxy::default();
        let mut view = View::default();
        let button = |x, pressed| Event::PointerButton {
            pos: pos2(x, 100.),
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::default(),
        };
        let moved = |x| Event::PointerMoved(pos2(x, 100.));
        let mut run = |n, events, focused, view: &View| {
            let out = ctx.run(
                RawInput {
                    time: Some(n as f64 / 60.),
                    events,
                    focused,
                    ..Default::default()
                },
                |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        let hit = ui.allocate_rect(
                            ui.available_rect_before_wrap(),
                            Sense::click_and_drag(),
                        );
                        camera.interact(ui, &hit, view);
                        let angle = camera.angle;
                        camera.interact(ui, &hit, view);
                        assert_eq!(camera.angle, angle);
                    });
                },
            );
            (
                camera.angle,
                camera.velocity.x,
                out.viewport_output[&ViewportId::ROOT]
                    .repaint_delay
                    .is_zero(),
            )
        };
        let start = run(0, vec![moved(100.)], true, &view);
        let idle = run(1, vec![], true, &view);
        assert!(idle.0 > start.0 && idle.0 - start.0 < 0.0005 && idle.2);
        let pressed = run(2, vec![button(100., true)], true, &view);
        assert_eq!(pressed.0, idle.0);
        assert_eq!(pressed.1, 0.);
        run(3, vec![moved(115.)], true, &view);
        let dragged = run(4, vec![moved(130.)], true, &view);
        assert!((dragged.0 - pressed.0 - 30. * DRAG_SCALE.x).abs() < 0.0001);
        let release = run(5, vec![button(136., false)], true, &view);
        assert!(release.0 > dragged.0 && release.1 > 1.);
        let coast = run(6, vec![], true, &view);
        assert!(coast.0 > release.0 && coast.1 < release.1 && coast.1 > DRIFT);
        assert_eq!(run(7, vec![], false, &view).0, coast.0);
        assert_eq!(run(60, vec![], true, &view).0, coast.0);
        view.reduced = true;
        for n in 61..65 {
            assert_eq!(run(n, vec![], true, &view).0, coast.0);
        }
        assert!(!run(65, vec![], true, &view).2);
        run(66, vec![button(136., true)], true, &view);
        run(67, vec![moved(120.)], true, &view);
        let manual = run(68, vec![button(110., false)], true, &view);
        assert!(manual.0 < coast.0 && manual.1 == 0.);
        view.reduced = false;
        view.animate = false;
        assert_eq!(run(69, vec![], true, &view).0, manual.0);
        view.animate = true;
        view.layout = 2;
        assert_eq!(run(70, vec![], true, &view).0, manual.0);
    }

    #[test]
    fn rotation_is_time_based_and_skips_duplicate_passes() {
        for hz in [30, 60, 90, 144] {
            let mut clock = OrbitClock::default();
            for frame in 0..hz {
                let value = clock.sample(frame, 1. / hz as f32, 1.);
                assert_eq!(value, clock.sample(frame, 0.1, 1.));
            }
            assert!((clock.phase - 1.).abs() < 0.00001);
            let after = clock.sample(hz, 2., 1.);
            assert!(after > 1. && after < 1.05);
        }
    }

    #[test]
    fn visible_orbit_requests_frames_without_input_or_jobs() {
        let ctx = Context::default();
        let sky = Sky::new(&ctx);
        let frame = |focused, reduced, position| {
            let mut phase = 0.;
            let out = ctx.run(
                RawInput {
                    focused,
                    ..Default::default()
                },
                |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        sky.orbit(ui, position, 42., TEXT, reduced);
                        phase = ui.data(|d| {
                            d.get_temp::<OrbitClock>(Id::new("bno.atom"))
                                .unwrap_or_default()
                                .phase
                        });
                    });
                },
            );
            (
                phase,
                out.viewport_output[&ViewportId::ROOT]
                    .repaint_delay
                    .is_zero(),
            )
        };
        let at = pos2(150., 150.);
        let (first, _) = frame(true, false, at);
        let (second, repaint) = frame(true, false, at);
        assert!(second > first && repaint);
        for (focused, reduced, pos) in [
            (true, true, at),
            (false, false, at),
            (true, false, pos2(-200., -200.)),
        ] {
            // egui may carry a prior repaint over by one frame.
            for _ in 0..3 {
                frame(focused, reduced, pos);
            }
            assert_eq!(frame(focused, reduced, pos), (second, false));
        }
        assert!(frame(true, false, at).0 > second);
    }
}
