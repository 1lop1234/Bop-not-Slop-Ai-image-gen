//! Final-render tools, with contextual guidance attached to controls.
use super::*;
use std::path::Path;

fn section_toggle(
    ui: &mut Ui,
    label: &'static str,
    help: &'static str,
    enabled: bool,
    body: impl FnOnce(&mut Ui),
) {
    let suffix = if enabled { "  ·  On" } else { "" };
    CollapsingHeader::new(format!("{label}{suffix}"))
        .id_salt(label)
        .icon(icons::disclosure)
        .show(ui, |ui| ui.push_id(label, body))
        .header_response
        .on_hover_text(help);
}

pub(super) fn offer(
    ui: &mut Ui,
    jobs: &[Job],
    weight: generation::Starter,
    download: &mut Option<String>,
) -> Option<PathBuf> {
    let state = jobs
        .iter()
        .rev()
        .find(|j| matches!(&j.task,Task::Weight(name) if name==&weight.name));
    if let Some(job) = state {
        if matches!(job.status, Status::Waiting | Status::Running) {
            ui.label("In queue");
            return None;
        }
        if job.status == Status::Done {
            if full(ui, &format!("Use {}", weight.name)).clicked() {
                return job.output.clone();
            }
            return None;
        }
    }
    ui.horizontal_wrapped(|ui| {
        icons::external_link(ui, &weight.license, &weight.source);
        if ui
            .small_button(format!("Get · {}", bytes(weight.bytes)))
            .on_hover_text(format!("Download {}. Check the terms first.", weight.name))
            .clicked()
        {
            *download = Some(weight.name);
        }
    });
    None
}

pub(super) fn tools(
    ui: &mut Ui,
    g: &mut Generation,
    family: &str,
    detector: Option<&Path>,
    jobs: &[Job],
    pick: &mut Option<Pick>,
) -> Option<String> {
    let mut download = None;
    let e = &mut g.effects;
    let standard = matches!(
        family,
        "SD 1.5" | "SDXL" | "SDXL 1.0" | "Pony" | "Illustrious" | "NoobAI"
    );
    let detail_ok = standard || family == "SD 2.1";
    section_toggle(
        ui,
        "ControlNet",
        "Guide pose or structure with a matching SD 1.5 or SDXL network and a prepared reference map.",
        e.control,
        |ui| {
            ui.add_enabled(
                standard || e.control,
                Checkbox::new(&mut e.control, "Use guide"),
            )
            .on_disabled_hover_text("Select an SD 1.5 or SDXL checkpoint first.");
            if !e.control {
                return;
            }
            if optional_file(ui, "Network", &mut e.control_model) {
                *pick = Some(Pick::ControlModel(family.to_owned()));
            }
            if family == "SD 1.5"
                && e.control_type == "canny"
                && e.control_model.is_none()
                && let Some(path) = offer(ui, jobs, generation::canny_weight(), &mut download)
            {
                e.control_model = Some(path);
                e.control_family = family.to_owned();
            }
            if optional_file(ui, "Guide image", &mut e.control_image) {
                *pick = Some(Pick::ControlImage);
            }
            ui.label("Guide type").on_hover_text("Supply an existing edge map, pose, depth map or other guide. For Union networks select the matching mode.");
            combo(ui, "kind", &mut e.control_type, generation::CONTROL_TYPES);
            ui.add(
                Slider::new(&mut e.control_strength, 0.01..=2.)
                    .step_by(0.01)
                    .text("Strength"),
            );
        },
    );
    section_toggle(
        ui,
        "High resolution",
        "Enlarge the latent image, then refine it in a second sampling pass.",
        e.hires,
        |ui| {
            ui.add_enabled(
                detail_ok || e.hires,
                Checkbox::new(&mut e.hires, "Second pass"),
            )
            .on_disabled_hover_text("Choose a standard SD or SDXL checkpoint first.");
            if e.hires {
                ui.add(
                    Slider::new(&mut e.percent, 110..=300)
                        .step_by(5.)
                        .suffix("%")
                        .text("Scale"),
                );
                ui.add(Slider::new(&mut e.second_steps, 1..=60).text("Steps"));
                ui.add(
                    Slider::new(&mut e.denoise, 0.05..=1.)
                        .step_by(0.01)
                        .text("Strength"),
                )
                .on_hover_text("Lower values keep more of the first composition.");
            }
        },
    );
    section_toggle(
        ui,
        "Regional prompts",
        "Draw boxes and write a prompt for each. Each region adds a separate masked pass, in order, before auto detail.",
        e.regional,
        |ui| {
            ui.add_enabled(
                detail_ok || e.regional,
                Checkbox::new(&mut e.regional, "Use regions"),
            )
            .on_disabled_hover_text("Select an SD or SDXL checkpoint.");
            if e.regional {
                regions(ui, e, g.width as f32 / g.height.max(1) as f32);
            }
        },
    );
    section_toggle(
        ui,
        "Auto detail",
        "Detect faces or hands on the finished render and refine only those regions. Get detectors in Setup.",
        e.detail,
        |ui| {
            if ui
                .add_enabled(
                    detail_ok || e.detail,
                    Checkbox::new(&mut e.detail, "Refine regions"),
                )
                .on_disabled_hover_text("Choose a standard SD or SDXL checkpoint first.")
                .changed()
                && e.detail
                && e.detector.is_none()
            {
                e.detector = detector.map(Path::to_owned);
            }
            if !e.detail {
                return;
            }
            ui.horizontal_wrapped(|ui| {
                for kind in ["Face", "Hand"] {
                    if let Some(path) = jobs.iter().rev().find_map(|job| {
                        if job.status == Status::Done
                            && matches!(&job.task,Task::Weight(name) if name.starts_with(kind))
                        {
                            job.output.as_ref()
                        } else {
                            None
                        }
                    }) && ui
                        .selectable_label(e.detector.as_ref() == Some(path), kind)
                        .clicked()
                    {
                        e.detector = Some(path.clone());
                    }
                }
            });
            if optional_file(ui, "Detector", &mut e.detector) {
                *pick = Some(Pick::DetailModel);
            }
            ui.add(
                Slider::new(&mut e.confidence, 0.05..=1.)
                    .step_by(0.01)
                    .text("Confidence"),
            )
            .on_hover_text("Raise to exclude uncertain detections.");
            ui.add(
                Slider::new(&mut e.detail_strength, 0.05..=1.)
                    .step_by(0.01)
                    .text("Strength"),
            );
            ui.add(
                TextEdit::multiline(&mut e.detail_prompt)
                    .desired_width(f32::INFINITY)
                    .desired_rows(2)
                    .hint_text("Region prompt"),
            )
            .on_hover_text(
                "Leave empty to keep the original prompt. One prompt applies to all detections.",
            );
        },
    );
    section_toggle(
        ui,
        "Upscale",
        "Enlarge the finished image locally. Lanczos needs no extra weights.",
        e.upscale,
        |ui| {
            ui.checkbox(&mut e.upscale, "Enlarge output");
            if e.upscale {
                combo(ui, "method", &mut e.upscaler, generation::UPSCALERS);
                if e.upscaler.starts_with("ESRGAN")
                    && optional_file(ui, "ESRGAN", &mut e.upscaler_model)
                {
                    *pick = Some(Pick::Upscaler);
                }
                if e.upscaler == "ESRGAN 4×"
                    && e.upscaler_model.is_none()
                    && let Some(path) = offer(ui, jobs, generation::esrgan_weight(), &mut download)
                {
                    e.upscaler_model = Some(path);
                }
            }
        },
    );
    if g.effects.upscale || g.effects.hires {
        let (w, h) = g.effects.output_size(g);
        if w > 4096 || h > 4096 {
            ui.colored_label(Color32::LIGHT_RED, "Limit · 4096 px")
                .on_hover_text("Reduce the starting canvas or scale.");
        } else {
            row(ui, "Output", &format!("{w} × {h}"));
        }
    }
    download
}

fn regions(ui: &mut Ui, e: &mut generation::Effects, ratio: f32) {
    let width = ui.available_width().min(170. * ratio);
    let size = vec2(width, width / ratio);
    let (r, hit) = ui.allocate_exact_size(size, Sense::drag());
    let id = hit.id.with("corner");
    let c = ui.visuals().hyperlink_color;
    let p = ui.painter_at(r);
    p.rect_filled(r, 8, PANEL);
    p.rect_stroke(r, 8, Stroke::new(1., LINE), StrokeKind::Inside);
    for (i, area) in e.regions.iter().enumerate() {
        let [x, y, a, b] = area.rect;
        let region = Rect::from_min_max(r.min + size * vec2(x, y), r.min + size * vec2(a, b));
        p.rect(
            region,
            4,
            c.gamma_multiply(0.12),
            Stroke::new(1., c),
            StrokeKind::Inside,
        );
        p.text(
            region.center(),
            Align2::CENTER_CENTER,
            (i + 1).to_string(),
            strong(13.),
            TEXT,
        );
    }
    if e.regions.is_empty() && !hit.dragged() {
        p.text(
            r.center(),
            Align2::CENTER_CENTER,
            "Drag to draw",
            strong(13.),
            MUTED,
        );
    }
    if hit.drag_started()
        && e.regions.len() < 4
        && let Some(origin) = ui.input(|i| i.pointer.press_origin())
    {
        ui.data_mut(|d| d.insert_temp(id, r.clamp(origin)));
    }
    if let Some(start) = ui.data(|d| d.get_temp::<Pos2>(id))
        && let Some(end) = hit.interact_pointer_pos()
    {
        let a = Rect::from_two_pos(start, r.clamp(end));
        p.rect_stroke(a, 3, Stroke::new(1., Color32::WHITE), StrokeKind::Inside);
        if hit.drag_stopped() && e.regions.len() < 4 && a.width() > 4. && a.height() > 4. {
            let min = (a.min - r.min) / size;
            let max = (a.max - r.min) / size;
            if (max.x - min.x).min(max.y - min.y) >= 0.02 {
                e.regions.push(generation::PromptRegion {
                    rect: [min.x, min.y, max.x, max.y],
                    strength: 0.55,
                    prompt: String::new(),
                });
            }
        }
    }
    if hit.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
        ui.data_mut(|d| d.remove::<Pos2>(id));
    }
    hit.on_hover_cursor(CursorIcon::Crosshair)
        .on_hover_text("Draw up to four areas on the canvas. Later areas can repaint overlaps.");
    if e.regions.len() < 4 && ui.small_button("Add region").clicked() {
        let x = if e.regions.len() % 2 == 1 { 0.5 } else { 0. };
        let y = if e.regions.len() >= 2 { 0.5 } else { 0. };
        e.regions.push(generation::PromptRegion {
            rect: [x, y, x + 0.5, 1.],
            prompt: String::new(),
            strength: 0.55,
        });
    }
    let mut remove = None;
    for (i, area) in e.regions.iter_mut().enumerate() {
        ui.push_id(i, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("{}", i + 1));
                let width = (ui.available_width() - 44.).max(64.);
                ui.add(
                    TextEdit::singleline(&mut area.prompt)
                        .desired_width(width)
                        .hint_text("Describe region"),
                );
                if Icon::Close.button(ui, "Remove region").clicked() {
                    remove = Some(i);
                }
            });
            ui.spacing_mut().slider_width = 90.;
            ui.add(Slider::new(&mut area.strength, 0.05..=1.).text("Strength"));
        });
    }
    if let Some(i) = remove {
        e.regions.remove(i);
    }
}
