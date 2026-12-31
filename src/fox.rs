//! Responsive BNO wordmark. The same geometry is baked into the desktop icon.
use eframe::egui::*;

const SIDE: usize = 96;
const TILE: &[u8; SIDE * SIDE * 4] = include_bytes!(concat!(env!("OUT_DIR"), "/bno.rgba"));
const MARK: &[u8; SIDE * SIDE * 4] = include_bytes!(concat!(env!("OUT_DIR"), "/fox.rgba"));

pub fn icon() -> IconData {
    IconData {
        rgba: TILE.to_vec(),
        width: SIDE as u32,
        height: SIDE as u32,
    }
}

fn texture(ctx: &Context) -> TextureHandle {
    let id = Id::new("bno.fox.mark");
    if let Some(handle) = ctx.data(|data| data.get_temp::<TextureHandle>(id)) {
        return handle;
    }
    let image = ColorImage::from_rgba_unmultiplied([SIDE, SIDE], MARK);
    let handle = ctx.load_texture("BNO fox", image, TextureOptions::LINEAR);
    ctx.data_mut(|data| data.insert_temp(id, handle.clone()));
    handle
}

fn wordmark(compact: bool, width: f32) -> Option<&'static str> {
    if !compact {
        Some("Bop not Slop")
    } else if width >= 980. {
        Some("Bno")
    } else {
        None
    }
}

pub fn brand(ui: &mut Ui, compact: bool, busy: bool, reduced: bool, accent: Color32) {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(39.), Sense::hover());
    response.on_hover_text("Bop not Slop");
    let tex = texture(ui.ctx());
    ui.painter().image(
        tex.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
        Color32::WHITE,
    );
    if busy && ui.is_rect_visible(rect) {
        // A small orbit outside the silhouette leaves the mark readable.
        let phase = crate::sky::orbit_phase(ui, "bno.busy", 4.5, reduced);
        for i in 0..if reduced { 1 } else { 9 } {
            let alpha = 1. - i as f32 / 9.;
            let pos = rect.center() + Vec2::angled(phase - i as f32 * 0.12) * 21.;
            ui.painter()
                .circle_filled(pos, 0.65 + 1.3 * alpha, accent.gamma_multiply(alpha));
        }
    }
    if let Some(name) = wordmark(compact, ui.ctx().screen_rect().width()) {
        ui.label(
            RichText::new(name)
                .font(crate::ui::strong(18.))
                .color(Color32::WHITE),
        );
        ui.add_space(if compact { 4. } else { 20. });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn responsive_lockup() {
        assert_eq!(wordmark(true, 900.), None);
        assert_eq!(wordmark(true, 1000.), Some("Bno"));
        assert_eq!(wordmark(false, 1360.), Some("Bop not Slop"));
    }

    #[test]
    fn window_and_navigation_share_the_fox() {
        let icon = icon();
        assert_eq!(icon.width as usize, SIDE);
        assert_eq!(icon.height as usize, SIDE);
        assert_eq!(icon.rgba[3], 0);
        let mut white = 0;
        for (tile, mark) in icon.rgba.chunks_exact(4).zip(MARK.chunks_exact(4)) {
            if mark[3] == 255 {
                assert_eq!(tile, &[255; 4]);
                white += 1;
            }
        }
        assert!(white > SIDE * SIDE / 5 && white < SIDE * SIDE / 2);
    }
}
