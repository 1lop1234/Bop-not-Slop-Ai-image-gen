//! A completed train job owns its sample renders. They use the ordinary
//! cancellable queue, after the trainer has released its device memory.
use super::*;
use crate::app::Msg;
use bop_not_slop::{
    catalog::{Kind, Model},
    generation::Generation,
    runtime::Job,
    training::review,
};

pub(super) fn compatible(base: &str, model: &Model) -> bool {
    model.kind == Kind::Checkpoint
        && model.path.is_some()
        && (model.family == base_name(base) || (base == "sdxl" && model.family == "SDXL 1.0"))
}

fn scene(t: &Training) -> String {
    if t.sample_prompt.trim().is_empty() {
        t.goal.validation(&t.trigger)
    } else {
        format!("{}, {}", t.trigger.trim(), t.sample_prompt.trim())
    }
}

fn second_scene(t: &Training) -> String {
    let prompt = match t.goal {
        Goal::Style => "a blue kingfisher on a reed above still water",
        Goal::Character => "wearing a red raincoat, close portrait, city at night",
        Goal::Object => "viewed from above, on a beach in sunlight",
        Goal::Concept => "a tree in a city square, at dawn, full view",
    };
    format!("{}, {prompt}", t.trigger.trim())
}

fn sample(t: &Training, previous: &Generation, weights: PathBuf, prompt: String) -> Generation {
    let edge = if t.base == "sdxl" { 768 } else { 512 };
    Generation {
        model: t.sample_model.clone().unwrap_or_default(),
        prompt,
        seed: t.sample_seed,
        width: edge,
        height: edge,
        steps: 16,
        loras: vec![Lora {
            path: weights,
            weight: t.sample_strength,
        }],
        low_memory: previous.low_memory,
        backend: previous.backend.clone(),
        threads: previous.threads,
        vram_gb: previous.vram_gb,
        ..Default::default()
    }
}

impl Studio {
    pub(super) fn validation_options(&mut self, ui: &mut Ui) {
        let worker = &self.s.workers.trainer;
        let t = &mut self.s.training;
        let v2 = training::studio_worker(worker);
        CollapsingHeader::new("Image preparation").icon(icons::disclosure).show(ui,|ui|{
            let ready=v2||t.masks||t.buckets;
            ui.add_enabled_ui(ready,|ui|{
                ui.checkbox(&mut t.buckets,"Keep aspect ratios").on_hover_text("Group images by shape, within the pixel budget. The preview outlines the actual crop.");
                ui.checkbox(&mut t.masks,"Focus on subject").on_hover_text("Use transparency, or isolate a plain background. Complex photos use a soft weight around your focus point. Review crops and focal points first.");
                ui.checkbox(&mut t.cache_encodings,"Reuse image and text encodings").on_hover_text("Keep derived data on this computer for future training runs.");
            });
            if !v2 {hint(ui,"Requires the v2 trainer");}
            if training::legacy_capable(worker)||t.legacy_gpu{
                ui.checkbox(&mut t.legacy_gpu,"FP32 GPU · experimental").on_hover_text("For older CUDA hardware without native BF16. Needs more memory. Start with SD 1.5 and Quick. Requires a compatible CUDA build.");
                if t.legacy_gpu {ui.colored_label(Color32::LIGHT_RED,"Higher VRAM use");}
            }
        });
        CollapsingHeader::new("Checkpoint samples").icon(icons::disclosure).show(ui,|ui|{
            ui.checkbox(&mut t.sample_checkpoints,"Render after training").on_hover_text("Queue a fixed test for each checkpoint and a second scene for the final LoRA. Adds render time. Training weights stay unchanged.");
            if !t.sample_checkpoints {return;}
            let candidates=self.models.iter().filter(|m|compatible(&t.base,m));
            let selected=t.sample_model.as_ref().or(Some(&self.s.gen_settings.model));
            let path=candidates.clone().find(|m|m.path.as_ref()==selected).or_else(||candidates.clone().next()).and_then(|m|m.path.clone());
            t.sample_model=path;
            ComboBox::from_id_salt("sample-checkpoint").icon(icons::combo_arrow)
                .selected_text(t.sample_model.as_deref().map(|p|short(&filename(p),23)).unwrap_or_else(||"Add a matching checkpoint".into()))
                .width(ui.available_width()).show_ui(ui,|ui|{
                    for m in candidates {
                        ui.selectable_value(&mut t.sample_model,m.path.clone(),short(&m.name,32)).on_hover_text(&m.name);
                    }
                }).response.on_hover_text("Used only to render comparison images. The training family is unchanged.");
            ui.add(TextEdit::singleline(&mut t.sample_prompt).hint_text("Test scene · auto")).on_hover_text(scene(t));
            ui.horizontal(|ui|{
                ui.label("Seed");
                ui.add(DragValue::new(&mut t.sample_seed));
            });
            ui.add(Slider::new(&mut t.sample_strength,0.05..=1.5).text("LoRA"));
        });
    }

    pub(crate) fn schedule_samples(&mut self, id: u64, t: &Training, output: &Path) -> usize {
        if !t.sample_checkpoints || t.sample_model.is_none() {
            return 0;
        }
        let Some(dir) = output.parent() else {
            return 0;
        };
        let mut targets = checkpoint_files(dir, &t.base)
            .into_iter()
            .map(|(_, p)| (p, scene(t)))
            .collect::<Vec<_>>();
        targets.push((output.to_owned(), scene(t)));
        targets.push((output.to_owned(), second_scene(t)));
        let total = targets.len();
        for (path, prompt) in targets {
            let g = sample(t, &self.s.gen_settings, path, prompt);
            let job = Job::new(Task::Generate(Box::new(g), Some(id)), &self.s.jobs);
            self.s.jobs.push(job);
        }
        total
    }

    pub(crate) fn check_samples(&self, parent: u64) -> bool {
        let Some(Task::Train(t)) = self.s.jobs.iter().find(|j| j.id == parent).map(|j| &j.task)
        else {
            return false;
        };
        let mut outputs = Vec::new();
        for j in &self.s.jobs {
            if matches!(j.task,Task::Generate(_,Some(id)) if id==parent) {
                if matches!(j.status, Status::Running | Status::Waiting) {
                    return true;
                }
                if let Some(p) = &j.output {
                    outputs.push((j.id, p.clone()));
                }
            }
        }
        if outputs.is_empty() {
            return true;
        }
        let settings = t.clone();
        self.spawn(move || {
            let data = training::inspect(&settings.folder)?;
            let signals = review::copy_batch(&outputs, &data, &settings);
            Ok(Msg::SampleReview(signals))
        });
        true
    }

    pub(super) fn sample_strip(&mut self, ui: &mut Ui) {
        let Some((parent, alternate)) = self.s.jobs.iter().rev().find_map(|job| {
            if let Task::Train(t) = &job.task
                && t.folder == self.s.training.folder
                && t.sample_checkpoints
                && job.status == Status::Done
            {
                return Some((job.id, second_scene(t)));
            }
            None
        }) else {
            return;
        };
        let mut entries = Vec::new();
        for (index, j) in self
            .s
            .jobs
            .iter()
            .rev()
            .filter(|j| matches!(j.task, Task::Generate(..)) && j.status == Status::Done)
            .enumerate()
        {
            if let Task::Generate(g, Some(id)) = &j.task
                && *id == parent
                && let Some(output) = &j.output
            {
                let label = g
                    .loras
                    .first()
                    .and_then(|l| l.path.file_stem())
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.rsplit_once("-step"))
                    .map(|(_, n)| format!("Step {n}"))
                    .unwrap_or_else(|| {
                        if g.prompt == alternate {
                            "New scene"
                        } else {
                            "Final"
                        }
                        .into()
                    });
                entries.push((
                    index,
                    j.id,
                    output.clone(),
                    label,
                    g.prompt.clone(),
                    j.note.clone(),
                ));
            }
        }
        if entries.is_empty() {
            return;
        }
        ui.push_id(("validation", parent), |ui| {
            ScrollArea::horizontal().max_height(110.).show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (index, id, p, label, prompt, note) in entries.into_iter().rev() {
                        ui.vertical(|ui| {
                            if let Some(tex) = self.texture(Some(&p), None, 160) {
                                let (tile, response) =
                                    ui.allocate_exact_size(vec2(72., 72.), Sense::click());
                                let size = tex.size_vec2();
                                let fit = 72. / size.x.max(size.y).max(1.);
                                Image::new(&tex).corner_radius(7).paint_at(
                                    ui,
                                    Rect::from_center_size(tile.center(), size * fit),
                                );
                                let response = response
                                    .on_hover_text(format!("{prompt}\nOpen in History to compare"));
                                if response.clicked() {
                                    self.history = index;
                                    self.s.viewing = Some(id);
                                    self.s.page = Page::History;
                                }
                            } else {
                                ui.allocate_space(vec2(72., 72.));
                            }
                            if !note.is_empty() {
                                ui.colored_label(Color32::LIGHT_RED, format!("{label} !"))
                                    .on_hover_text(note);
                            } else {
                                hint(ui, label);
                            }
                        });
                    }
                });
            });
        });
    }

    pub(super) fn review_tools(&mut self, ui: &mut Ui) {
        let Some(data) = &self.data else { return };
        if self.analyzing { ui.label("Analyzing…"); }
        else if ui.button("Analyze").on_hover_text("Check framing, caption variety, similar images and low detail. Your files stay intact.").clicked(){
            self.analyzing=true;
            let data=data.clone();
            let settings=self.s.training.clone();
            let epoch=self.review_epoch;
            self.spawn(move|| Ok(Msg::Review(epoch,review::inspect(&data,&settings))));
        }
        if let Some(review) = &self.review {
            ui.menu_button(format!("Report · {}", review.inspected), |ui| {
                ui.set_width(320.);
                ScrollArea::vertical().max_height(270.).show(ui, |ui| {
                    if review.similar.is_empty()
                        && review.soft.is_empty()
                        && review.problems.is_empty()
                    {
                        ui.label("No issues flagged.");
                    }
                    for s in &review.problems {
                        ui.label(s);
                    }
                    for (a, b) in &review.similar {
                        ui.label(format!("Similar · {} / {}", filename(a), filename(b)));
                    }
                    for p in &review.soft {
                        ui.label(format!("Low detail · {}", filename(p)));
                    }
                });
            })
            .response
            .on_hover_text("Results from your last analysis. Recheck after edits.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn render_samples_keep_prompt_and_seed_and_do_not_mutate_create() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let mut app = Studio::new(
            &Context::default(),
            temp.path().join("data"),
            std::time::Instant::now(),
        )?;
        let t = Training {
            sample_checkpoints: true,
            sample_model: Some("standard.safetensors".into()),
            sample_prompt: "snow".into(),
            sample_seed: 37,
            ..Default::default()
        };
        let g = app.s.gen_settings.clone();
        std::fs::write(temp.path().join("style-sdxl-step5.safetensors"), [])?;
        assert_eq!(
            app.schedule_samples(72, &t, &temp.path().join("style-sdxl.safetensors")),
            3
        );
        assert_eq!(g, app.s.gen_settings);
        for (n, j) in app.s.jobs.iter().enumerate() {
            let Task::Generate(g, Some(72)) = &j.task else {
                panic!()
            };
            assert_eq!(g.seed, 37);
            assert_eq!(g.prompt.contains("snow"), n < 2);
            assert_eq!(g.model, t.sample_model.clone().unwrap());
        }
        Ok(())
    }
}
