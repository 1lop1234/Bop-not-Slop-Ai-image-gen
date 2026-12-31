use crate::{icons::Icon, sky::*};
use eframe::egui::*;
use std::path::{Path, PathBuf};

pub fn setup(ctx: &Context) {
    let mut f = FontDefinitions::default();
    for (key, bytes) in [
        (
            "sans",
            include_bytes!("../assets/OpenSans-Regular.ttf").as_slice(),
        ),
        (
            "strong",
            include_bytes!("../assets/OpenSans-Semibold.ttf").as_slice(),
        ),
    ] {
        f.font_data
            .insert(key.into(), FontData::from_static(bytes).into());
    }
    let mut bold = f.families[&FontFamily::Proportional].clone();
    bold.insert(0, "strong".into());
    f.families.insert(FontFamily::Name("strong".into()), bold);
    f.families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "sans".into());
    ctx.set_fonts(f);
    ctx.set_visuals(Visuals::dark());
    ctx.style_mut(|s| {
        s.animation_time = 0.145;
        s.spacing.item_spacing = vec2(9., 8.);
        s.spacing.button_padding = vec2(11., 6.);
        s.spacing.interact_size.y = 28.;
        s.spacing.text_edit_width = 175.;
        let bar = &mut s.spacing.scroll;
        bar.floating = true;
        bar.bar_width = 8.;
        bar.floating_width = 4.;
        bar.floating_allocated_width = 5.;
        bar.dormant_handle_opacity = 0.34;
        bar.active_handle_opacity = 0.52;
        bar.interact_handle_opacity = 0.78;
        s.spacing.slider_width = 135.;
        s.spacing.combo_width = 118.;
        s.visuals.override_text_color = Some(TEXT);
        s.visuals.panel_fill = Color32::TRANSPARENT;
        s.visuals.window_fill = PANEL;
        s.visuals.window_stroke = Stroke::new(1., LINE);
        s.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1., LINE);
        s.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1., MUTED);
        s.visuals.widgets.inactive.bg_fill = Color32::from_rgb(14, 24, 41);
        s.visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(13, 22, 39);
        s.visuals.widgets.inactive.bg_stroke = Stroke::new(1., LINE);
        s.visuals.widgets.hovered.bg_stroke = Stroke::new(1., THEMES[0]);
        s.visuals.widgets.hovered.bg_fill = Color32::from_rgb(24, 44, 67);
        s.visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(24, 44, 67);
        s.visuals.extreme_bg_color = Color32::from_rgb(6, 12, 23);
        for state in [
            &mut s.visuals.widgets.inactive,
            &mut s.visuals.widgets.hovered,
            &mut s.visuals.widgets.active,
            &mut s.visuals.widgets.open,
        ] {
            state.corner_radius = CornerRadius::same(8);
        }
        s.text_styles
            .insert(TextStyle::Body, FontId::proportional(14.));
        s.text_styles
            .insert(TextStyle::Button, FontId::proportional(13.));
        s.text_styles.insert(TextStyle::Heading, strong(21.));
    });
}
pub fn strong(n: f32) -> FontId {
    FontId::new(n, FontFamily::Name("strong".into()))
}
pub fn section(ui: &mut Ui, s: &str) {
    ui.add_space(3.);
    ui.label(
        RichText::new(s.to_uppercase())
            .font(strong(11.))
            .extra_letter_spacing(1.5)
            .color(MUTED),
    );
}
pub fn hint(ui: &mut Ui, s: impl Into<String>) {
    ui.label(RichText::new(s).color(MUTED).size(12.));
}
pub fn title(ui: &mut Ui, s: &str) {
    ui.label(RichText::new(s).font(strong(17.)));
}
pub fn rule(ui: &mut Ui) {
    ui.add(Separator::default().spacing(11.));
}
pub fn card() -> Frame {
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(7, 13, 25, 244))
        .stroke(Stroke::new(1., LINE))
        .inner_margin(16)
        .corner_radius(16)
}
pub fn pill(ui: &mut Ui, s: &str, on: bool, c: Color32) -> Response {
    let mut b = Button::new(RichText::new(s).size(13.).color(if on { c } else { TEXT }))
        .corner_radius(16)
        .min_size(vec2(0., 31.));
    if on {
        b = b
            .fill(c.gamma_multiply(0.14))
            .stroke(Stroke::new(1., c.gamma_multiply(0.58)));
    }
    ui.add(b).on_hover_cursor(CursorIcon::PointingHand)
}
pub fn primary(ui: &mut Ui, s: &str, c: Color32) -> Response {
    ui.add(
        Button::new(
            RichText::new(s)
                .font(strong(14.))
                .color(Color32::from_rgb(6, 14, 26)),
        )
        .fill(c)
        .corner_radius(9)
        .min_size(vec2(ui.available_width(), 37.)),
    )
    .on_hover_cursor(CursorIcon::PointingHand)
}
pub fn full(ui: &mut Ui, s: &str) -> Response {
    ui.add(Button::new(s).min_size(vec2(ui.available_width(), 32.)))
        .on_hover_cursor(CursorIcon::PointingHand)
}
pub fn show_panel(ctx: &Context, left: bool, width: f32, id: &str, body: impl FnOnce(&mut Ui)) {
    panel_frame(ctx, left, width, id, |ui| panel_scroll(ui, id, 0., body));
}

pub(super) fn panel_scroll(ui: &mut Ui, id: &str, footer: f32, body: impl FnOnce(&mut Ui)) {
    ScrollArea::vertical()
        .id_salt(id)
        .max_height((ui.available_height() - footer).max(64.))
        .auto_shrink(false)
        .show(ui, |ui| {
            ui.style_mut().wrap_mode = Some(TextWrapMode::Wrap);
            ui.spacing_mut().slider_width = (ui.available_width() - 106.).clamp(68., 135.);
            body(ui);
        });
}

pub(super) fn panel_frame(
    ctx: &Context,
    left: bool,
    width: f32,
    id: &str,
    body: impl FnOnce(&mut Ui),
) {
    let side = if left {
        SidePanel::left(Id::new(id))
    } else {
        SidePanel::right(Id::new(id))
    };
    let frame = Frame::new().inner_margin(Margin {
        left: if left { 16 } else { 6 },
        right: if left { 6 } else { 16 },
        top: 4,
        bottom: 12,
    });
    let min = match id {
        "filters" => 198.,
        "compose" => 246.,
        "training" => 288.,
        _ => 224.,
    };
    let fraction = if id == "training" { 0.52 } else { 0.36 };
    let max = (ctx.screen_rect().width() * fraction).clamp(width, 680.);
    side.frame(frame)
        .resizable(true)
        .default_width(width)
        .width_range(min..=max)
        .show_separator_line(false)
        .show(ctx, |ui| {
            card().show(ui, |ui| {
                ui.set_min_height(ui.available_height());
                ui.set_min_width(ui.available_width());
                body(ui);
            });
        });
}
pub fn combo(ui: &mut Ui, id: &str, value: &mut String, choices: &[&str]) {
    ComboBox::from_id_salt(id)
        .icon(crate::icons::combo_arrow)
        .selected_text(value.as_str())
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for &s in choices {
                ui.selectable_value(value, s.to_owned(), s);
            }
        });
}
pub fn row(ui: &mut Ui, key: &str, value: &str) {
    ui.horizontal(|ui| {
        hint(ui, key);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(Label::new(RichText::new(value).size(13.)).truncate())
                .on_hover_text(value);
        });
    });
}
pub fn bytes(n: u64) -> String {
    if n == 0 {
        "Unknown size".into()
    } else if n >= 1_000_000_000 {
        format!("{:.2} GB", n as f32 / 1e9)
    } else {
        format!("{:.1} MB", n as f32 / 1e6)
    }
}
pub fn filename(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
pub fn optional_file(ui: &mut Ui, label: &str, path: &mut Option<PathBuf>) -> bool {
    let mut pick = false;
    ui.horizontal(|ui| {
        if let Some(p) = path {
            if Icon::Close.button(ui, "Remove file").clicked() {
                *path = None;
            } else {
                pick = ui
                    .button(format!("{label}   {}", short(&filename(p), 18)))
                    .on_hover_text(p.display().to_string())
                    .clicked();
            }
        } else {
            pick = Icon::Add.action(ui, label).clicked();
        }
    });
    pick
}
pub fn picture(ui: &mut Ui, texture: &TextureHandle, space: Vec2) -> Response {
    let native = texture.size_vec2();
    let fit = (space.x / native.x).min(space.y / native.y).max(0.01);
    let (rect, response) = ui.allocate_exact_size(space, Sense::hover());
    let rect = Rect::from_center_size(rect.center(), native * fit);
    ui.painter().image(
        texture.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
        Color32::WHITE,
    );
    ui.interact(rect, response.id.with("photo"), Sense::click_and_drag())
}

/// Pointer and keyboard toggle. The thumb follows the same value exposed to accessibility.
pub fn switch(ui: &mut Ui, text: &str, value: &mut bool, color: Color32, reduced: bool) {
    let (r, mut response) = ui.allocate_exact_size(vec2(ui.available_width(), 23.), Sense::click());
    if response.clicked() {
        *value = !*value;
        response.mark_changed();
    }
    response
        .widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, ui.is_enabled(), *value, text));
    let t = if reduced {
        f32::from(*value)
    } else {
        ui.ctx().animate_bool_with_time(response.id, *value, 0.13)
    };
    let p = ui.painter();
    p.text(
        r.left_center(),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(13.),
        if response.hovered() { color } else { TEXT },
    );
    let track = Rect::from_center_size(r.right_center() - vec2(15., 0.), vec2(29., 16.));
    let fill = if *value {
        color.gamma_multiply(0.85)
    } else {
        LINE
    };
    p.rect_filled(track, 8, fill);
    if response.has_focus() {
        p.rect_stroke(
            track.expand(2.),
            10,
            Stroke::new(1., color),
            StrokeKind::Outside,
        );
    }
    p.circle_filled(
        track.left_center() + vec2(8. + t * 13., 0.),
        6.,
        Color32::WHITE,
    );
    response.on_hover_cursor(CursorIcon::PointingHand);
}

#[cfg(test)]
mod panel_tests {
    use super::*;
    #[test]
    fn both_panel_edges_drag_and_leave_room_for_the_canvas() {
        for left in [true, false] {
            let ctx = Context::default();
            setup(&ctx);
            let frame = |edge: f32, pressed: Option<bool>| {
                let pos = pos2(if left { edge } else { 1000. - edge }, 200.);
                let mut events = vec![Event::PointerMoved(pos)];
                if let Some(pressed) = pressed {
                    events.push(Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    });
                }
                let _ = ctx.run(
                    RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000., 650.))),
                        events,
                        ..Default::default()
                    },
                    |ctx| {
                        show_panel(ctx, left, 284., "compose", |ui| {
                            ui.label("Panel");
                        });
                    },
                );
                eframe::egui::containers::panel::PanelState::load(&ctx, Id::new("compose"))
                    .unwrap()
                    .size()
                    .x
            };
            let initial = frame(284., None);
            frame(initial, Some(true));
            assert!(frame(338., None) > initial);
            assert!(frame(500., None) <= 360.);
            assert!(frame(150., None) < initial);
            assert!(frame(150., Some(false)) >= 246.);
        }
    }
}
