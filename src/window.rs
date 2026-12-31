//! Frameless desktop shell. The navigation row shares the sky with every workspace.
use crate::sky::{MUTED, TEXT};
use eframe::egui::*;

#[derive(Clone, Copy, PartialEq)]
enum Action {
    Minimize,
    Maximize,
    Restore,
    Close,
}
impl Action {
    fn label(self) -> &'static str {
        match self {
            Self::Minimize => "Minimize",
            Self::Maximize => "Maximize",
            Self::Restore => "Restore",
            Self::Close => "Close",
        }
    }
    fn command(self) -> ViewportCommand {
        match self {
            Self::Minimize => ViewportCommand::Minimized(true),
            Self::Maximize | Self::Restore => ViewportCommand::Maximized(self == Self::Maximize),
            Self::Close => ViewportCommand::Close,
        }
    }
    fn paint(self, p: &Painter, center: Pos2, color: Color32) {
        let xy = |x, y| center + vec2(x, y);
        let stroke = Stroke::new(1.35, color);
        let outline =
            |a, b| p.rect_stroke(Rect::from_min_max(a, b), 2., stroke, StrokeKind::Middle);
        match self {
            Self::Minimize => {
                p.line_segment([xy(-5.5, 3.5), xy(5.5, 3.5)], stroke);
            }
            Self::Maximize => {
                outline(xy(-5.5, -5.), xy(5.5, 5.));
            }
            Self::Restore => {
                outline(xy(-6., -2.5), xy(2.5, 6.));
                p.add(Shape::line(
                    vec![
                        xy(-2.5, -4.),
                        xy(-2.5, -6.),
                        xy(6., -6.),
                        xy(6., 2.5),
                        xy(4.5, 2.5),
                    ],
                    stroke,
                ));
            }
            Self::Close => {
                for sign in [-1., 1.] {
                    p.line_segment([xy(-5., -5. * sign), xy(5., 5. * sign)], stroke);
                }
            }
        }
    }
}

fn maximized(ctx: &Context) -> bool {
    ctx.input(|i| i.viewport().maximized.unwrap_or_default())
}

/// Register the background first so foreground actions always win hit testing.
pub fn drag_region(ui: &mut Ui) {
    let mut rect = ui.max_rect();
    rect.max.y = rect.min.y + 39.;
    rect = rect.expand2(vec2(0., 7.));
    let hit = ui.interact(rect, ui.id().with("title-drag"), Sense::click_and_drag());
    if hit.double_clicked_by(PointerButton::Primary) {
        ui.ctx()
            .send_viewport_cmd(ViewportCommand::Maximized(!maximized(ui.ctx())));
    } else if hit.drag_started_by(PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
    }
}

pub fn controls(ui: &mut Ui, compact: bool) {
    let middle = if maximized(ui.ctx()) {
        Action::Restore
    } else {
        Action::Maximize
    };
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.x = 1.;
        // Layout is right to left.
        for a in [Action::Close, middle, Action::Minimize] {
            let (r, response) =
                ui.allocate_exact_size(vec2(if compact { 32. } else { 38. }, 33.), Sense::click());
            response.widget_info(|| {
                WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), a.label())
            });
            let active = response.hovered() || response.has_focus();
            if active {
                let ink = if a == Action::Close {
                    Color32::from_rgb(204, 49, 76)
                } else {
                    TEXT.gamma_multiply(0.1)
                };
                ui.painter().rect_filled(r, 9., ink);
            }
            a.paint(
                ui.painter(),
                r.center(),
                if active { Color32::WHITE } else { MUTED },
            );
            if response.on_hover_text(a.label()).clicked() {
                ui.ctx().send_viewport_cmd(a.command());
            }
        }
    });
    ui.add_space(if compact { 3. } else { 9. });
}

fn edge(r: Rect, pos: Pos2) -> Option<(ResizeDirection, CursorIcon)> {
    use ResizeDirection::*;
    if !r.contains(pos) {
        return None;
    }
    let x = (pos.x - r.left()).min(r.right() - pos.x);
    let y = (pos.y - r.top()).min(r.bottom() - pos.y);
    if x.min(y) > 5. {
        return None;
    }
    let left = pos.x < r.center().x;
    let top = pos.y < r.center().y;
    Some(if x.max(y) <= 13. {
        match (left, top) {
            (true, true) => (NorthWest, CursorIcon::ResizeNwSe),
            (false, false) => (SouthEast, CursorIcon::ResizeNwSe),
            (true, false) => (SouthWest, CursorIcon::ResizeNeSw),
            (false, true) => (NorthEast, CursorIcon::ResizeNeSw),
        }
    } else if x < y {
        (if left { West } else { East }, CursorIcon::ResizeHorizontal)
    } else {
        (if top { North } else { South }, CursorIcon::ResizeVertical)
    })
}

pub fn resize(ctx: &Context) {
    if maximized(ctx) || ctx.input(|i| i.viewport().fullscreen.unwrap_or(false)) {
        return;
    }
    if let Some(pos) = ctx.pointer_hover_pos()
        && let Some((dir, cursor)) = edge(ctx.screen_rect(), pos)
        && ctx.dragged_id().is_none()
    {
        ctx.set_cursor_icon(cursor);
        if ctx.input(|i| i.pointer.primary_pressed()) {
            ctx.send_viewport_cmd(ViewportCommand::BeginResize(dir));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edges_have_priority_only_on_outer_margin() {
        let r = Rect::from_min_size(Pos2::ZERO, vec2(900., 620.));
        assert!(matches!(
            edge(r, pos2(890., 618.)),
            Some((ResizeDirection::SouthEast, _))
        ));
        assert!(matches!(
            edge(r, pos2(450., 1.)),
            Some((ResizeDirection::North, _))
        ));
        assert!(edge(r, pos2(885., 23.)).is_none());
        assert!(edge(r, pos2(-1., 16.)).is_none());
    }
}

#[cfg(test)]
mod interaction {
    use crate::app::{Page, Studio};
    use eframe::egui::*;
    use std::time::Instant;

    fn frame(app: &mut Studio, t: f64, events: Vec<Event>) -> Vec<ViewportCommand> {
        let ctx = app.ctx.clone();
        let raw = RawInput {
            time: Some(t),
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900., 620.))),
            events,
            ..Default::default()
        };
        let output = ctx.run(raw, |ctx| app.draw(ctx));
        output
            .viewport_output
            .get(&ViewportId::ROOT)
            .unwrap()
            .commands
            .clone()
    }
    fn mouse(p: Pos2, down: bool) -> Event {
        Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed: down,
            modifiers: Modifiers::NONE,
        }
    }
    #[test]
    fn native_commands_and_navigation_do_not_overlap() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let mut app = Studio::new(
            &Context::default(),
            temp.path().to_path_buf(),
            Instant::now(),
        )?;
        frame(&mut app, 0., vec![]);
        frame(&mut app, 0.1, vec![]);
        for (n, x) in [810., 842., 875., 285., 600., 600.].into_iter().enumerate() {
            let t = if n == 5 { 4.22 } else { n as f64 + 0.12 };
            let p = pos2(x, 31.);
            frame(&mut app, t, vec![Event::PointerMoved(p), mouse(p, true)]);
            let out = frame(&mut app, t + 0.04, vec![mouse(p, false)]);
            assert!(
                match n {
                    0 => out.contains(&ViewportCommand::Minimized(true)),
                    1 | 5 => out.contains(&ViewportCommand::Maximized(true)),
                    2 => out.contains(&ViewportCommand::Close),
                    3 => app.s.page == Page::Train && !out.contains(&ViewportCommand::StartDrag),
                    _ => !out.contains(&ViewportCommand::Maximized(true)),
                },
                "action {n}: {out:?}"
            );
        }
        let p = pos2(580., 24.);
        frame(&mut app, 5., vec![Event::PointerMoved(p), mouse(p, true)]);
        let out = frame(&mut app, 5.05, vec![Event::PointerMoved(p + vec2(20., 0.))]);
        assert!(out.contains(&ViewportCommand::StartDrag), "{out:?}");
        Ok(())
    }
}
