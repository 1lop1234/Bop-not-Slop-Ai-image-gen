//! Renderer and trainer use different memory controls. The renderer has
//! an explicit VRAM budget. The trainer can reduce its training resolution.
use crate::{app::Studio, icons, sky::accent, ui::*};
use bop_not_slop::{
    generation::Generation,
    training::{self, Training},
};
use eframe::egui::*;
use std::path::Path;

pub(crate) struct Memory {
    free_vram_mib: u32,
    free_ram: Option<u64>,
    color: Color32,
    reduced: bool,
}

fn suggested_budget(free_mib: u32) -> u32 {
    // Only used after the user enables a manual limit. Leave some memory for
    // the desktop. When detection is unavailable, offer an editable 4 GiB.
    if free_mib == 0 {
        4
    } else {
        (free_mib.saturating_sub(768) / 1024).clamp(1, 1024)
    }
}

impl Memory {
    pub(crate) fn from_studio(app: &Studio) -> Self {
        Self {
            free_vram_mib: app.vram,
            free_ram: app.available_ram,
            color: accent(app.s.view.theme),
            reduced: app.s.view.reduced,
        }
    }

    fn toggle(&self, ui: &mut Ui, title: &str, value: &mut bool, help: &str) {
        ui.push_id(title, |ui| {
            switch(ui, title, value, self.color, self.reduced)
        })
        .response
        .on_hover_text(help);
    }

    fn free_vram(&self, ui: &mut Ui) {
        let value = if self.free_vram_mib == 0 {
            "Unknown".to_owned()
        } else {
            format!("{:.1} GiB", self.free_vram_mib as f32 / 1024.)
        };
        ui.scope(|ui| row(ui, "Free VRAM", &value)).response.on_hover_text(
            "Startup snapshot for a single NVIDIA device. Availability can change. Automatic budgeting uses the renderer’s own device readings.",
        );
    }

    pub(crate) fn generation(&self, ui: &mut Ui, g: &mut Generation) {
        let cpu = g.backend == "cpu";
        let summary = if cpu {
            "CPU".to_owned()
        } else if g.vram_gb != 0 {
            format!("{} GiB", g.vram_gb)
        } else if g.low_memory {
            "Saver".to_owned()
        } else {
            "Auto".to_owned()
        };
        CollapsingHeader::new(format!("VRAM  ·  {summary}"))
            .id_salt("generation-vram")
            .icon(icons::disclosure)
            .default_open(false)
            .show(ui, |ui|{
                if cpu {
                    hint(ui, "CPU uses system RAM");
                } else {
                    self.free_vram(ui);
                }
                self.toggle(ui, "Save memory", &mut g.low_memory,
                    "Tile VAE decoding and split guidance into two passes. This can help a large image fit. It can slow rendering and affect fine detail.");
                if cpu { return; }
                let id = ui.id().with("manual-vram");
                let mut manual = g.vram_gb != 0;
                self.toggle(ui, "Limit VRAM", &mut manual,
                    "Set a budget for managed GPU buffers. Total usage can exceed this value. Leave off to let the renderer fit the model automatically.");
                if manual {
                    if g.vram_gb == 0 {
                        g.vram_gb = ui.data(|d| d.get_temp(id))
                            .unwrap_or_else(||suggested_budget(self.free_vram_mib));
                    }
                    ui.horizontal(|ui|{
                        ui.label("Budget");
                        ui.add(DragValue::new(&mut g.vram_gb).range(1..=1024).suffix(" GiB"))
                            .on_hover_text("Drag or click to enter a value. A smaller budget can move more weights to RAM and slow rendering.");
                    });
                    if self.free_vram_mib > 0 && g.vram_gb.saturating_mul(1024) > self.free_vram_mib {
                        ui.colored_label(Color32::from_rgb(255,186,108), "Above startup VRAM")
                            .on_hover_text("Budget exceeds the NVIDIA memory available at startup. Other devices may differ.");
                    }
                } else if g.vram_gb != 0 {
                    ui.data_mut(|d| d.insert_temp(id, g.vram_gb));
                    g.vram_gb = 0;
                }
            }).header_response.on_hover_text("Lower peak memory or set a GPU budget. Either option uses a fresh render process for each image.");
    }

    pub(crate) fn training(&self, ui: &mut Ui, t: &mut Training, count: usize, worker: &Path) {
        let name = filename(worker).to_ascii_lowercase();
        let cpu_only = matches!(
            name.as_str(),
            "bop-trainer" | "bop-trainer.exe" | "bop-trainer-v2" | "bop-trainer-v2.exe"
        );
        let cpu = cpu_only || t.force_cpu;
        let mut estimate = training::memory_gib(t, count);
        if t.legacy_gpu && !cpu {
            estimate = estimate.saturating_mul(2);
        }
        // The 128px CPU fixture alone peaked above 9 GiB.
        let budget = if cpu { estimate.max(10) } else { estimate };
        let summary = if worker.as_os_str().is_empty() {
            "VRAM & RAM".into()
        } else if cpu {
            format!("VRAM  ·  CPU  ·  ~{budget} GiB RAM")
        } else {
            format!("VRAM  ·  ~{budget} GiB")
        };
        CollapsingHeader::new(summary)
            .id_salt("training-vram")
            .icon(icons::disclosure)
            .default_open(false)
            .show(ui, |ui| {
                if cpu {
                    row(ui, "CPU estimate", &format!("~{budget} GiB RAM"));
                    if let Some(bytes) = self.free_ram {
                        row(ui, "Free at startup", &format!("{:.1} GiB", bytes as f64 / 1073741824.));
                    }
                } else {
                    self.free_vram(ui);
                    row(ui, "GPU estimate", &format!("~{budget} GiB"));
                }
                if cpu_only {
                    hint(ui, "CPU trainer uses system RAM");
                } else if t.force_cpu || training::supports_cpu_override(worker) {
                    self.toggle(ui, "Force CPU", &mut t.force_cpu,
                        "Use system RAM instead of the GPU on a patched BNO trainer. CPU training can be much slower. Turn off to restore automatic device selection.");
                }
                let lighter = t.light_size();
                if lighter < t.size || t.lighter_crops {
                    self.toggle(ui, "Smaller crops", &mut t.lighter_crops,
                        "Reduce the resolution used for training. Rank and repeats stay unchanged. Finer details can be lost. Turn off to restore the requested size.");
                    if lighter < t.size {
                        row(ui, if t.lighter_crops {"Using"}else{"If enabled"}, &format!("{lighter} px"));
                    }
                } else {
                    hint(ui, "Already using small crops");
                }
            }).header_response.on_hover_text("A rough memory allowance for this dataset and trainer. The rendering model is unloaded before training. Training has no hard VRAM limit.");
        if cpu
            && self
                .free_ram
                .is_some_and(|free| free < u64::from(budget) << 30)
        {
            ui.colored_label(Color32::from_rgb(255, 186, 108), "Low system memory")
                .on_hover_text("Estimate exceeds RAM available at startup. Try smaller crops or SD 1.5 with Quick.");
        } else if !cpu
            && name.contains("cuda")
            && self.free_vram_mib > 0
            && estimate.saturating_mul(1024) > self.free_vram_mib
        {
            ui.colored_label(Color32::LIGHT_RED, "Low NVIDIA VRAM")
                .on_hover_text("Training may exceed free GPU memory at startup. Try smaller crops or a CPU trainer.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_budget_starts_below_known_free_memory() {
        assert_eq!(suggested_budget(5917), 5);
        assert_eq!(suggested_budget(8192), 7);
        assert_eq!(suggested_budget(0), 4);
        assert_eq!(suggested_budget(489), 1);
        assert_eq!(suggested_budget(u32::MAX), 1024);
    }

    // Click the real labels in the headless panel. This covers menu state,
    // switch hit targets and the settings handed to the queue.
    fn frame(
        ctx: &Context,
        click: Option<Pos2>,
        mut draw: impl FnMut(&mut Ui),
    ) -> std::collections::HashMap<String, Pos2> {
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(240., 540.))),
            ..Default::default()
        };
        if let Some(pos) = click {
            input.events.push(Event::PointerMoved(pos));
            for pressed in [true, false] {
                input.events.push(Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                });
            }
        }
        let out = ctx.run(input, |ctx| {
            CentralPanel::default().show(ctx, |ui| {
                ui.style_mut().animation_time = 0.;
                draw(ui);
            });
        });
        out.shapes
            .into_iter()
            .filter_map(|s| {
                if let Shape::Text(t) = s.shape {
                    Some((t.galley.text().to_owned(), t.pos + t.galley.size() / 2.))
                } else {
                    None
                }
            })
            .collect()
    }

    fn fixture() -> Memory {
        Memory {
            free_vram_mib: 5917,
            free_ram: None,
            color: Color32::WHITE,
            reduced: true,
        }
    }

    #[test]
    fn renderer_budget_is_opt_in_and_remembers_a_manual_limit() {
        let ctx = Context::default();
        let memory = fixture();
        let mut g = Generation::default();
        let show = |target, g: &mut Generation| frame(&ctx, target, |ui| memory.generation(ui, g));
        let closed = show(None, &mut g);
        assert!(!closed.contains_key("Limit VRAM"));
        show(Some(closed["VRAM  ·  Auto"]), &mut g);
        let labels = show(None, &mut g);
        show(Some(labels["Limit VRAM"]), &mut g);
        assert_eq!(g.vram_gb, 5);
        g.vram_gb = 3;
        let labels = show(None, &mut g);
        show(Some(labels["Limit VRAM"]), &mut g);
        assert_eq!(g.vram_gb, 0);
        show(Some(labels["Limit VRAM"]), &mut g);
        assert_eq!(g.vram_gb, 3);
        show(Some(labels["Save memory"]), &mut g);
        assert!(g.low_memory);
    }

    #[test]
    fn training_switches_depend_on_the_worker() {
        let ctx = Context::default();
        let memory = fixture();
        let mut t = Training::default();
        let show = |target, t: &mut Training, exe: &str| {
            frame(&ctx, target, |ui| memory.training(ui, t, 3, Path::new(exe)))
        };
        let closed = show(None, &mut t, "bop-trainer");
        assert!(!closed.contains_key("Smaller crops"));
        let header = *closed
            .iter()
            .find(|(key, _)| key.starts_with("VRAM"))
            .unwrap()
            .1;
        show(Some(header), &mut t, "bop-trainer");
        let labels = show(None, &mut t, "bop-trainer");
        assert!(!labels.contains_key("Force CPU"));
        show(Some(labels["Smaller crops"]), &mut t, "bop-trainer");
        assert_eq!(t.effective_size(), 384);
        let labels = show(None, &mut t, "bop-trainer-cuda.exe");
        show(Some(labels["Force CPU"]), &mut t, "bop-trainer-cuda.exe");
        assert!(t.force_cpu);
    }
}
