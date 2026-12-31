#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
mod app;
mod captions;
mod discover;
mod fox;
pub mod icons;
mod live;
mod presets;
mod setup_ui;
mod sky;
mod studio;
mod train_ui;
mod ui;
mod window;
use eframe::egui;
use std::sync::Arc;

fn main() {
    if bop_not_slop::generation::persistent::worker_entry() {
        return;
    }
    if let Err(e) = start() {
        rfd::MessageDialog::new()
            .set_title("Bop not Slop")
            .set_level(rfd::MessageLevel::Error)
            .set_description(format!("Could not start Bop Not Slop. {e}"))
            .show();
        std::process::exit(1);
    }
}
fn start() -> eframe::Result<()> {
    let t = std::time::Instant::now();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_decorations(false)
            .with_inner_size([1360., 850.])
            .with_min_inner_size([900., 620.])
            .with_icon(Arc::new(fox::icon())),
        ..Default::default()
    };
    eframe::run_native(
        "Bop not Slop",
        options,
        Box::new(move |cc| {
            let root = directories::ProjectDirs::from("studio", "BopNotSlop", "Bop Not Slop")
                .ok_or("No user data directory available")?
                .data_local_dir()
                .to_path_buf();
            Ok(Box::new(app::Studio::new(&cc.egui_ctx, root, t)?))
        }),
    )
}
#[cfg(test)]
mod screens;
