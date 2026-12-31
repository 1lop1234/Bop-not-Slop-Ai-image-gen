#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
mod app;
mod benchmark;
mod captions;
mod discover;
mod fox;
pub mod icons;
mod instance;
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

const APP_NAME: &str = "Bop not Slop";

fn main() {
    if bop_not_slop::generation::persistent::worker_entry() {
        return;
    }
    if let Err(e) = start() {
        rfd::MessageDialog::new()
            .set_title(APP_NAME)
            .set_level(rfd::MessageLevel::Error)
            .set_description(format!("Could not start Bop Not Slop. {e}"))
            .show();
        std::process::exit(1);
    }
}
fn start() -> Result<(), Box<dyn std::error::Error>> {
    let t = std::time::Instant::now();
    let root = directories::ProjectDirs::from("studio", "BopNotSlop", "Bop Not Slop")
        .ok_or("No user data directory available")?
        .data_local_dir()
        .to_path_buf();
    // Keep the same lock through Studio shutdown. A second click never creates a window.
    let Some(workspace) = instance::Workspace::claim(root)? else {
        #[cfg(windows)]
        instance::activate();
        return Ok(());
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_decorations(false)
            .with_inner_size([1360., 850.])
            .with_min_inner_size([900., 620.])
            .with_icon(Arc::new(fox::icon())),
        ..Default::default()
    };
    let (restart, pending) = std::sync::mpsc::channel();
    eframe::run_native(
        APP_NAME,
        options,
        Box::new(move |cc| {
            let mut studio = app::Studio::from_workspace(&cc.egui_ctx, workspace, t)?;
            studio.restart = Some(restart);
            Ok(Box::new(studio))
        }),
    )?;
    if let Ok(update) = pending.try_recv()
        && let Err(e) = update.restart()
    {
        rfd::MessageDialog::new()
            .set_title("BNO update stopped")
            .set_level(rfd::MessageLevel::Error)
            .set_description(format!("{e:#}"))
            .show();
    }
    Ok(())
}
#[cfg(test)]
mod screens;
