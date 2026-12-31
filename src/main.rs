#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
mod app;
mod discover;
mod sky;
mod studio;
mod ui;
use eframe::egui;
use std::sync::Arc;

fn main() {
    if let Err(e) = start() {
        rfd::MessageDialog::new()
            .set_title("Bop Not Slop")
            .set_level(rfd::MessageLevel::Error)
            .set_description(format!("Could not start Bop Not Slop. {e}"))
            .show();
        std::process::exit(1);
    }
}
fn start() -> eframe::Result<()> {
    let t = std::time::Instant::now();
    let mut icon = Vec::new();
    for y in -48..48i32 {
        for x in -48..48i32 {
            let (x, y) = (x as f32, y as f32);
            let r = x.hypot(y);
            let a = ((x + y) * 0.8).hypot((x - y) * 1.8);
            let b = ((x - y) * 0.8).hypot((x + y) * 1.8);
            icon.extend(if r > 47. {
                [0, 0, 0, 0]
            } else if r < 7. {
                [247, 251, 255, 255]
            } else if (a - 41.).abs() < 2.5 || (b - 41.).abs() < 2.5 {
                [133, 217, 255, 255]
            } else {
                [9, 24, 47, 255]
            });
        }
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360., 850.])
            .with_min_inner_size([900., 620.])
            .with_icon(Arc::new(egui::IconData {
                width: 96,
                height: 96,
                rgba: icon,
            })),
        ..Default::default()
    };
    eframe::run_native(
        "Bop Not Slop",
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
