//! Ordered ADetailer passes. The selected tab belongs to the view, and each
//! file or download request keeps the index of the pass that started it.
use super::*;
use bop_not_slop::{
    catalog::{Kind, Model},
    generation::{DetailPass, DetailSlot},
};
use std::path::Path;

type Download = (String, usize, DetailSlot);

#[derive(Default)]
pub(super) struct Sources<'a> {
    pub models: &'a [Model],
    pub detector: Option<&'a Path>,
    pub jobs: &'a [Job],
}

struct Panel<'a> {
    index: usize,
    folders: &'a mut detector_folders::Folders,
    models: &'a [Model],
    detector: Option<&'a Path>,
    jobs: &'a [Job],
    pick: &'a mut Option<Pick>,
    download: Option<Download>,
}

pub(super) fn show(
    ui: &mut Ui,
    g: &mut Generation,
    family: &str,
    Sources {
        models,
        detector,
        jobs,
    }: Sources<'_>,
    folders: &mut detector_folders::Folders,
    pick: &mut Option<Pick>,
) -> Option<Download> {
    let mut panel = Panel {
        index: 0,
        folders,
        models,
        detector,
        jobs,
        pick,
        download: None,
    };
    let e = &mut g.effects;
    let supported = matches!(
        family,
        "SD 1.5" | "SD 2.1" | "SDXL" | "SDXL 1.0" | "Pony" | "Illustrious" | "NoobAI"
    );
    let title = if e.detail {
        "ADetailer  ·  On"
    } else {
        "ADetailer"
    };
    CollapsingHeader::new(title)
        .id_salt("ADetailer")
        .icon(icons::disclosure)
        .show_unindented(ui, |ui| {
            let toggled = ui.add_enabled(
                supported || e.detail,
                Checkbox::new(&mut e.detail, "Enable ADetailer"),
            )
            .on_disabled_hover_text("Choose an SD or SDXL checkpoint first.")
            .on_hover_text("Refine detected areas after generation. Turn off to keep your settings for later.")
            .changed();
            if toggled && e.detail
                && let Some(first) = e.passes.first()
                && first.detector.is_none()
                && let Some(path) = detector
            {
                e.select_detail_file(0, DetailSlot::Detector, path.to_owned());
            }
            if !e.detail {
                return;
            }
            if g.init.is_some() {
                ui.checkbox(&mut e.skip_img2img, "Skip img2img")
                    .on_hover_text("Run ADetailer directly on the source image without resampling the whole image first.");
            }
            ui.spacing_mut().item_spacing = vec2(5., 6.);
            ui.spacing_mut().button_padding.x = 5.;
            ui.spacing_mut().slider_width = (ui.available_width() - 128.).clamp(40., 170.);
            panel.index = tabs(ui, &mut e.passes);
            ui.push_id(("detail", panel.index), |ui| {
                panel.pass(ui, &mut e.passes[panel.index]);
            });
            fold(ui, "All passes", "Seed and file settings for the whole stack.", |ui| {
                ui.checkbox(&mut e.same_seed, "Reuse seed")
                    .on_hover_text("Use the same seed for each pass.");
                ui.checkbox(&mut e.save_before, "Save before ADetailer")
                    .on_hover_text("Save a copy of the image before the first detail pass.");
                ui.checkbox(&mut e.save_masks, "Save mask previews")
                    .on_hover_text("Save the areas selected for inpainting.");
                if e.save_before || e.save_masks {
                    panel.file(ui, "Output folder", &mut e.detail_dir, DetailSlot::Directory);
                }
                panel.folders.show(ui,panel.pick);
                if e.passes.len() > 1 {
                    let count = e.passes.len();
                    let busy = jobs.iter().any(|job| {
                        matches!(job.status, Status::Waiting | Status::Running)
                            && job.detail_target.is_some_and(|(index, _)| index == count - 1)
                    });
                    let remove = ui.add_enabled(!busy, Button::new("Remove last pass").small())
                        .on_disabled_hover_text("Wait for this pass’s detector download to finish.");
                    Popup::menu(&remove).show(|ui| {
                        if ui.button(format!("Remove pass {count} and its settings")).clicked() {
                            e.passes.pop();
                            ui.close();
                        }
                    });
                }
            });
            rule(ui);
        })
        .header_response
        .on_hover_text("Automatically refine faces, hands or other detected areas after rendering.");
    panel.download
}

// Unindented headers preserve room for sliders in the narrow Create sidebar.
fn fold(ui: &mut Ui, label: &str, help: &str, body: impl FnOnce(&mut Ui)) {
    CollapsingHeader::new(label)
        .icon(icons::disclosure)
        .show_unindented(ui, |ui| ui.push_id(label, body))
        .header_response
        .on_hover_text(help);
}

fn tabs(ui: &mut Ui, passes: &mut Vec<DetailPass>) -> usize {
    if passes.is_empty() {
        passes.push(DetailPass {
            enabled: true,
            ..Default::default()
        });
    }
    let id = ui.make_persistent_id("adetailer-pass");
    let mut index = ui
        .data(|d| d.get_temp::<usize>(id))
        .unwrap_or(0)
        .min(passes.len() - 1);
    ui.horizontal_wrapped(|ui| {
        for (i, pass) in passes.iter().enumerate() {
            let label = (i + 1).to_string();
            let active = if pass.enabled { "On" } else { "Off" };
            let detector = pass.detector.as_deref().map(filename).unwrap_or_default();
            let r = ui
                .add(
                    Button::new(&label)
                        .min_size(vec2(26., 28.))
                        .selected(index == i),
                )
                .on_hover_text(format!("Pass {label}  ·  {active}\n{detector}"));
            if pass.enabled {
                ui.painter().circle_filled(
                    r.rect.center_bottom() - vec2(0., 3.),
                    1.6,
                    ui.visuals().hyperlink_color,
                );
            }
            if r.clicked() {
                index = i;
            }
        }
        if passes.len() < 8 && Icon::Add.button(ui, "Add a detail pass").clicked() {
            index = passes.len();
            passes.push(DetailPass {
                enabled: true,
                ..Default::default()
            });
        }
    });
    ui.data_mut(|d| d.insert_temp(id, index));
    index
}

impl Panel<'_> {
    fn pass(&mut self, ui: &mut Ui, pass: &mut DetailPass) {
        ui.checkbox(&mut pass.enabled, format!("Enable pass {}", self.index + 1))
            .on_hover_text(
                "Passes run in order. Disable a pass to skip it without losing its settings.",
            );
        if !pass.enabled {
            return;
        }
        self.detector_field(ui, &mut pass.detector, DetailSlot::Detector);
        if onnx(pass) {
            pass.hd = false;
        }
        for (id, text, label) in [
            ("positive", &mut pass.prompt, "Detail prompt"),
            ("negative", &mut pass.negative, "Negative prompt"),
        ] {
            let rect = models::prompt_field(ui, id, text, 2, 6, label);
            ui.interact(rect, ui.id().with(("help", id)), Sense::hover())
                .on_hover_text("Blank keeps the original. Insert it with [PROMPT]. Use [SEP] for the next area or [SKIP] to leave one unchanged.");
        }
        fold(
            ui,
            "Detection",
            "Choose which areas to refine and in what order.",
            |ui| detection(ui, pass),
        );
        fold(
            ui,
            "Mask preprocessing",
            "Move, grow or combine the selected areas.",
            |ui| masks(ui, pass),
        );
        fold(
            ui,
            "Inpaint parameters",
            "Refinement strength, crop, sampling, models and face restoration.",
            |ui| {
                inpaint(ui, pass);
                sampling(ui, pass);
                self.weights(ui, pass);
            },
        );
        fold(
            ui,
            "ControlNet",
            "Use a structural guide for this pass.",
            |ui| self.control(ui, pass),
        );
    }

    fn file(&mut self, ui: &mut Ui, label: &str, path: &mut Option<PathBuf>, slot: DetailSlot) {
        if optional_file(ui, label, path) {
            *self.pick = Some(Pick::DetailFile(self.index, slot));
        }
    }

    fn detector_field(&mut self, ui: &mut Ui, selected: &mut Option<PathBuf>, slot: DetailSlot) {
        let restore = slot == DetailSlot::RestoreDetector;
        let mut available = vec![];
        let mut missing = vec![];
        for weight in generation::starter_weights().into_iter().skip(1) {
            if restore && !weight.name.starts_with("Face") && !weight.name.starts_with("Portrait") {
                continue;
            }
            let saved = self
                .jobs
                .iter()
                .rev()
                .find(|job| matches!(&job.task, Task::Weight(name) if name == &weight.name));
            if let Some(job) = saved
                && job.status == Status::Done
                && let Some(path) = &job.output
            {
                available.push((path.as_path(), weight.name));
            } else {
                let queued = saved
                    .is_some_and(|job| matches!(job.status, Status::Running | Status::Waiting));
                missing.push((weight, queued));
            }
        }
        if !restore
            && let Some(path) = self.detector
            && !available.iter().any(|(p, _)| *p == path)
        {
            available.push((path, filename(path)));
        }
        let title = if restore {
            "Face detector"
        } else {
            "Choose detector"
        };
        let current = selected.as_deref().map(|path| {
            available
                .iter()
                .find(|(p, _)| *p == path)
                .map_or_else(|| filename(path), |(_, label)| label.clone())
        });
        ComboBox::from_id_salt(("detector", self.index, restore))
            .icon(icons::combo_arrow)
            .width(ui.available_width())
            .truncate()
            .selected_text(current.as_deref().unwrap_or(title))
            .show_ui(ui, |ui| {
                // Folder entries are already unique. Deduplicate only against
                // installed presets, and format names only while the list is open.
                let installed = available.len();
                for path in &self.folders.files {
                    if !available[..installed].iter().any(|(p, _)| *p == path) {
                        available.push((path, filename(path)));
                    }
                }
                for (path, label) in available {
                    if ui
                        .selectable_label(selected.as_deref() == Some(path), label)
                        .on_hover_text(path.display().to_string())
                        .clicked()
                    {
                        *selected = Some(path.to_owned());
                    }
                }
                if ui
                    .selectable_label(false, "Browse…")
                    .on_hover_text("Choose a compatible detector from disk.")
                    .clicked()
                {
                    *self.pick = Some(Pick::DetailFile(self.index, slot));
                }
                if ui.selectable_label(false, "Add detector folder").clicked() {
                    *self.pick = Some(Pick::DetectorFolder);
                }
                if selected.is_some() && ui.selectable_label(false, "Clear detector").clicked() {
                    *selected = None;
                }
            });
        if missing.is_empty() {
            return;
        }
        let download = |ui: &mut Ui| {
            for (weight, queued) in missing {
                let kind = weight.name.split_whitespace().next().unwrap_or("Detector");
                if queued {
                    ui.weak(format!("{kind} · In queue"));
                    continue;
                }
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(format!("Get {kind} · {}", bytes(weight.bytes)))
                        .on_hover_text(format!(
                            "Download {} for this pass. Review the model terms first.",
                            weight.name
                        ))
                        .clicked()
                    {
                        self.download = Some((weight.name.clone(), self.index, slot));
                    }
                    icons::external_link(ui, &weight.license, &weight.source);
                });
            }
        };
        if selected.is_none() {
            download(ui);
        } else {
            fold(
                ui,
                "More detectors",
                "Download a detector for this pass.",
                download,
            );
        }
    }

    fn weights(&mut self, ui: &mut Ui, pass: &mut DetailPass) {
        ui.checkbox(&mut pass.use_checkpoint, "Separate checkpoint")
            .on_hover_text("Choose a different base for this pass. Use a compatible family for the current model stack.");
        if pass.use_checkpoint {
            ComboBox::from_id_salt("detail-checkpoint")
                .icon(icons::combo_arrow)
                .width(ui.available_width())
                .truncate()
                .selected_text(
                    pass.checkpoint
                        .as_deref()
                        .map(filename)
                        .unwrap_or_else(|| "Choose checkpoint".into()),
                )
                .show_ui(ui, |ui| {
                    for model in self.models.iter().filter(|m| m.kind == Kind::Checkpoint) {
                        let Some(path) = model.path.as_ref() else {
                            continue;
                        };
                        if ui
                            .selectable_label(
                                pass.checkpoint.as_ref() == Some(path),
                                format!("{} · {}", model.name, model.family),
                            )
                            .on_hover_text(path.display().to_string())
                            .clicked()
                        {
                            pass.checkpoint = Some(path.clone());
                        }
                    }
                    if ui.selectable_label(false, "Browse…").clicked() {
                        *self.pick = Some(Pick::DetailFile(self.index, DetailSlot::Checkpoint));
                    }
                });
        }
        ui.checkbox(&mut pass.use_vae, "Separate VAE")
            .on_hover_text("Use another image encoder and decoder for this pass.");
        if pass.use_vae {
            self.file(ui, "VAE", &mut pass.vae, DetailSlot::Vae);
        }
        ui.checkbox(&mut pass.use_modules, "Separate modules")
            .on_hover_text("Override text encoders for this pass.");
        if pass.use_modules {
            self.file(ui, "CLIP L", &mut pass.clip_l, DetailSlot::ClipL);
            self.file(ui, "CLIP G", &mut pass.clip_g, DetailSlot::ClipG);
            self.file(ui, "T5 XXL", &mut pass.t5xxl, DetailSlot::T5xxl);
        }
        if ui
            .checkbox(&mut pass.restore_face, "Restore faces")
            .on_hover_text("Run a local face refinement after this pass. This adds rendering time.")
            .changed()
            && pass.restore_face
            && pass.restore_detector.is_none()
        {
            pass.restore_detector = pass
                .detector
                .as_deref()
                .into_iter()
                .chain(self.detector)
                .find(|path| {
                    matches!(
                        filename(path).to_lowercase().as_str(),
                        "face_yolov8n.safetensors" | "face_yolov8s.safetensors"
                    )
                })
                .map(Path::to_owned)
                .or_else(|| {
                    self.jobs.iter().rev().find_map(|job| {
                        let Task::Weight(name) = &job.task else {
                            return None;
                        };
                        if job.status == Status::Done
                            && (name.starts_with("Face") || name.starts_with("Portrait"))
                        {
                            job.output.clone()
                        } else {
                            None
                        }
                    })
                });
        }
        if pass.restore_face {
            self.detector_field(ui, &mut pass.restore_detector, DetailSlot::RestoreDetector);
        }
    }

    fn control(&mut self, ui: &mut Ui, pass: &mut DetailPass) {
        combo(
            ui,
            "guide",
            &mut pass.control,
            &["None", "Inherit", "Custom"],
        );
        if pass.control == "None" {
            return;
        }
        if pass.control == "Custom" {
            self.file(ui, "Network", &mut pass.control_model, DetailSlot::Network);
            ui.scope(|ui| self.file(ui, "Guide image", &mut pass.control_image, DetailSlot::Guide))
                .response.on_hover_text("Without a guide image, Canny finds edges automatically. Tile and repaint use the current crop. Other types need a prepared guide image.");
            hint(ui, "Guide type");
            combo(
                ui,
                "kind",
                &mut pass.control_type,
                generation::CONTROL_TYPES,
            );
            ui.add(
                Slider::new(&mut pass.control_strength, 0.0..=2.)
                    .step_by(0.01)
                    .text("Weight"),
            )
            .on_hover_text("How strongly the guide affects the inpainted area.");
        }
        let start_max = (pass.control_end - 0.01).max(0.);
        ui.add(
            Slider::new(&mut pass.control_start, 0.0..=start_max)
                .step_by(0.01)
                .text("Start"),
        )
        .on_hover_text("Fraction of the sampling process at which guidance begins.");
        let end_min = (pass.control_start + 0.01).min(1.);
        ui.add(
            Slider::new(&mut pass.control_end, end_min..=1.)
                .step_by(0.01)
                .text("End"),
        )
        .on_hover_text("Fraction of the sampling process at which guidance ends.");
    }
}

fn onnx(pass: &DetailPass) -> bool {
    pass.detector
        .as_deref()
        .and_then(Path::extension)
        .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
}

fn detection(ui: &mut Ui, p: &mut DetailPass) {
    let segment = onnx(p);
    ui.add(TextEdit::singleline(&mut p.classes).desired_width(f32::INFINITY)
        .hint_text(if segment { "Classes · person" } else { "Detector classes" }))
        .on_hover_text("Enter class names or numeric IDs separated by commas. Use * for every class. The person detector also supports objects such as cat, dog and car.");
    ui.add_enabled(!segment, Checkbox::new(&mut p.hd, "High resolution"))
        .on_hover_text(
            "Detect at 1024 × 1024 instead of 640 × 640. Slower, but can find smaller areas.",
        )
        .on_disabled_hover_text("The person segmentation model uses a fixed 640 × 640 input.");
    ui.add(
        Slider::new(&mut p.confidence, 0.01..=1.)
            .step_by(0.01)
            .text("Confidence"),
    )
    .on_hover_text("Discard detections below this confidence.");
    ui.add(
        Slider::new(&mut p.min_ratio, 0.0..=p.max_ratio)
            .step_by(0.001)
            .text("Min area"),
    )
    .on_hover_text("Smallest allowed bounding box as a fraction of the image area.");
    ui.add(
        Slider::new(&mut p.max_ratio, p.min_ratio..=1.)
            .step_by(0.001)
            .text("Max area"),
    )
    .on_hover_text("Largest allowed bounding box as a fraction of the image area.");
    ui.add(Slider::new(&mut p.top_k, 0..=32).text("Keep top"))
        .on_hover_text("Keep the best N detections. Zero keeps them all.");
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut p.by_confidence, false, "Area")
            .on_hover_text("Prefer larger detections when limiting the count.");
        ui.selectable_value(&mut p.by_confidence, true, "Confidence")
            .on_hover_text("Prefer higher confidence detections when limiting the count.");
    });
    ui.label("Mask order")
        .on_hover_text("Sets the order for per-area prompts.");
    combo(
        ui,
        "sort",
        &mut p.sort,
        &["None", "Left to right", "Center to edge", "Largest first"],
    );
}

fn masks(ui: &mut Ui, p: &mut DetailPass) {
    ui.add(Slider::new(&mut p.offset_x, -256..=256).text("X offset"))
        .on_hover_text("Move right with positive pixels, left with negative pixels.");
    ui.add(Slider::new(&mut p.offset_y, -256..=256).text("Y offset"))
        .on_hover_text("Move up with positive pixels, down with negative pixels.");
    ui.add(Slider::new(&mut p.dilate, -256..=256).text("Dilation"))
        .on_hover_text("Grow a mask with positive values. Use negative values for erosion.");
    ui.label("Merge masks")
        .on_hover_text("Keep areas separate, repaint them together, or invert the combined mask to change the background.");
    combo(
        ui,
        "merge",
        &mut p.merge,
        &["None", "Merge", "Merge and Invert"],
    );
}

fn inpaint(ui: &mut Ui, p: &mut DetailPass) {
    ui.add(
        Slider::new(&mut p.strength, 0.0..=1.)
            .step_by(0.01)
            .text("Denoising"),
    )
    .on_hover_text(
        "How much to change the selected area. Lower values preserve more of the original.",
    );
    ui.add(Slider::new(&mut p.power, -10.0..=10.).step_by(0.05).text("Power"))
        .on_hover_text("Dynamic denoising. Zero keeps the same strength. Positive values reduce changes on larger areas.");
    ui.add(Slider::new(&mut p.blur, 0..=64).text("Mask blur"))
        .on_hover_text("Feather the mask edges in pixels for a softer blend.");
    ui.checkbox(&mut p.only_masked, "Inpaint only masked")
        .on_hover_text("Zoom in on the selected area while refining it. Turn off to use the whole image for context.");
    if p.only_masked {
        ui.add(Slider::new(&mut p.padding, 0..=256).text("Padding"))
            .on_hover_text("Extra pixels around the area to include for context.");
    }
    ui.checkbox(&mut p.use_size, "Separate resolution")
        .on_hover_text("Set the working resolution of this pass. The finished image keeps its original dimensions.");
    if p.use_size {
        ui.add(
            Slider::new(&mut p.width, 64..=4096)
                .step_by(64.)
                .text("Width"),
        );
        ui.add(
            Slider::new(&mut p.height, 64..=4096)
                .step_by(64.)
                .text("Height"),
        );
    } else {
        ui.label("Match area size").on_hover_text(
            "Off uses the original resolution. Strict matches the detected shape at about one megapixel. Free matches its shape at the original pixel count.",
        );
        combo(ui, "size", &mut p.match_size, &["Off", "Strict", "Free"]);
    }
}

fn sampling(ui: &mut Ui, p: &mut DetailPass) {
    ui.checkbox(&mut p.use_steps, "Separate steps")
        .on_hover_text("Use a different step count for this pass.");
    if p.use_steps {
        ui.add(
            Slider::new(&mut p.steps, 1..=250)
                .logarithmic(true)
                .text("Steps"),
        );
    }
    ui.checkbox(&mut p.use_cfg, "Separate CFG scale")
        .on_hover_text("Adjust how strongly this pass follows its prompt.");
    if p.use_cfg {
        ui.add(
            Slider::new(&mut p.cfg, 0.0..=100.)
                .step_by(0.1)
                .text("CFG scale"),
        );
    }
    ui.checkbox(&mut p.use_sampler, "Separate sampler")
        .on_hover_text("Override the sampler, scheduler or both.");
    if p.use_sampler {
        for (label, value, choices) in [
            ("Sampler", &mut p.sampler, generation::SAMPLERS),
            ("Scheduler", &mut p.scheduler, generation::SCHEDULERS),
        ] {
            let inherit = format!("Same {}", label.to_lowercase());
            ComboBox::from_id_salt(label)
                .icon(icons::combo_arrow)
                .width(ui.available_width())
                .truncate()
                .selected_text(if value.is_empty() {
                    &inherit
                } else {
                    value.as_str()
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(value, String::new(), &inherit);
                    for &choice in choices {
                        ui.selectable_value(value, choice.to_owned(), choice);
                    }
                });
        }
    }
    ui.checkbox(&mut p.use_noise, "Noise multiplier")
        .on_hover_text("Scale the initial noise applied to this area.");
    if p.use_noise {
        ui.add(
            Slider::new(&mut p.noise, 0.5..=1.5)
                .step_by(0.01)
                .text("Noise"),
        );
    }
}
