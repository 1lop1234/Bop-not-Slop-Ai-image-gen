//! Keep the editable training project distinct from the frozen queue entry.
use super::*;
use bop_not_slop::catalog::{Kind, Model};

pub(super) fn family(model: &Model) -> Option<&'static str> {
    if model.kind != Kind::Checkpoint || model.path.is_none() {
        return None;
    }
    match model.family.as_str() {
        "SD 1.5" => Some("sd15"),
        "SD 2.1" => Some("sd21"),
        "SDXL" | "SDXL 1.0" | "Pony" | "Illustrious" | "Animagine XL" => Some("sdxl"),
        _ => None,
    }
}

pub(super) fn title(path: &Path, max: usize) -> String {
    short(&path.file_stem().unwrap_or_default().to_string_lossy(), max)
}

fn local(model: &Model) -> bool {
    family(model).is_some()
        && model
            .path
            .as_ref()
            .and_then(|p| p.extension())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
}

fn select(t: &mut Training, key: &str, model: Option<&Model>, follow: bool) {
    let path = model.and_then(|m| m.path.as_ref());
    t.follow_create = follow;
    if t.checkpoint.as_ref() != path || t.base != key {
        t.resume = None;
        t.checkpoint = path.cloned();
        t.sample_model = t.checkpoint.clone();
        if t.base != key {
            t.base = key.into();
            t.apply_preference(t.preference);
        }
    }
    if t.sample_model.is_none() {
        t.sample_model.clone_from(&t.checkpoint);
    }
    t.checkpoint_sha256 = model
        .filter(|m| m.sha256.len() == 64)
        .map(|m| m.sha256.clone());
    t.checkpoint_stamp = model.and_then(|m| {
        Some(training::CheckpointStamp {
            bytes: m.bytes,
            modified_ms: m.modified_ms?,
        })
    });
}

fn sync(t: &mut Training, current: Option<&Model>, create: &Path) {
    if !t.follow_create || t.resume.is_some() {
        return;
    }
    if let Some(model) = current.filter(|m| local(m))
        && let Some(key) = family(model)
    {
        select(t, key, Some(model), true);
    } else if !create.as_os_str().is_empty() {
        // A missing/unsupported Create entry must never silently become stock.
        if t.checkpoint.as_deref() != Some(create) {
            t.checkpoint = Some(create.to_owned());
            t.checkpoint_sha256 = None;
            t.checkpoint_stamp = None;
            t.sample_model = None;
        }
    } else if t.checkpoint.is_some() {
        // Keep the last explicit path until the user chooses a different base.
        t.follow_create = false;
    }
}

impl Studio {
    pub(crate) fn picked_training_base(&mut self, folder: PathBuf, model: Model) {
        if self.s.training.folder != folder {
            return;
        }
        if let Some(key) = family(&model).filter(|_| local(&model)) {
            select(&mut self.s.training, key, Some(&model), false);
            self.merge(vec![model]);
            self.mark_changed();
        } else {
            self.error("Choose a complete SD 1.5, SD 2.1 or SDXL SafeTensors checkpoint.");
        }
    }

    pub(super) fn training_base(&mut self, ui: &mut Ui) -> bool {
        let create = &self.s.gen_settings.model;
        let current = self.models.iter().find(|m| m.path.as_ref() == Some(create));
        let t = &mut self.s.training;
        sync(t, current, create);
        let label = match t.checkpoint.as_deref() {
            Some(p) if t.follow_create => format!("Create · {}", title(p, 22)),
            Some(p) => title(p, 30),
            None => format!("Standard · {}", base_name(&t.base)),
        };
        let unsupported =
            t.follow_create && !create.as_os_str().is_empty() && !current.is_some_and(local);
        let tip = match t.checkpoint.as_ref() {
            Some(p) if unsupported => format!(
                "{}\nChoose a complete, supported training checkpoint.",
                p.display()
            ),
            Some(p) => format!(
                "{}\n{} · Uses the complete local checkpoint. Allow one extra copy on disk while training. Missing CLIP tokenizers download once.",
                p.display(),
                base_name(&t.base)
            ),
            None => {
                "Use the standard weights for this family. The trainer downloads them if needed."
                    .into()
            }
        };
        ui.label("Training base").on_hover_text("Follow the selection in Create, pin a local checkpoint or use a standard base. Queued jobs keep their own choice.");
        let mut browse = false;
        ComboBox::from_id_salt("trainbase")
            .icon(icons::combo_arrow)
            .selected_text(label)
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                if let Some(model) = current.filter(|m| local(m))
                    && let Some(key) = family(model)
                    && ui
                        .selectable_label(
                            t.follow_create,
                            format!("Create · {}", short(&model.name, 24)),
                        )
                        .on_hover_text("Follow Create until you choose a specific base.")
                        .clicked()
                {
                    select(t, key, Some(model), true);
                }
                if ui.button("Choose file…").clicked() {
                    browse = true;
                    ui.close();
                }
                rule(ui);
                for key in ["sdxl", "sd15", "sd21"] {
                    if ui
                        .selectable_label(
                            t.checkpoint.is_none() && t.base == key,
                            format!("Standard · {}", base_name(key)),
                        )
                        .clicked()
                    {
                        select(t, key, None, false);
                    }
                }
                rule(ui);
                for model in self.models.iter().filter(|m| local(m)) {
                    let Some(path) = model.path.as_ref() else {
                        continue;
                    };
                    let Some(key) = family(model) else {
                        continue;
                    };
                    if ui
                        .selectable_label(
                            !t.follow_create && t.checkpoint.as_ref() == Some(path),
                            short(&model.name, 30),
                        )
                        .on_hover_text(format!("{} · {}", base_name(key), path.display()))
                        .clicked()
                    {
                        select(t, key, Some(model), false);
                    }
                }
            })
            .response
            .on_hover_text(tip);
        if t.checkpoint.is_none() {
            icons::external_link(
                ui,
                "Review base terms",
                match t.base.as_str() {
                    "sdxl" => "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
                    "sd21" => "https://huggingface.co/nlightcho/stable-diffusion-2-1",
                    _ => "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
                },
            );
        } else if !unsupported {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(base_name(&t.base)).color(MUTED).size(12.))
                    .on_hover_text("SD 1.5 and SDXL use epsilon prediction. SD 2.1 uses velocity prediction. Check the model card if the file has no prediction metadata.");
                icons::external_link(ui, "CLIP L", "https://huggingface.co/openai/clip-vit-large-patch14")
                    .on_hover_text("Tokenizer, 2.2 MB if missing.");
                if t.base == "sdxl" {
                    icons::external_link(ui, "CLIP G", "https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k")
                        .on_hover_text("Second tokenizer, 2.2 MB if missing.");
                }
            });
        }
        if browse {
            let folder = t.folder.clone();
            self.pick(Pick::TrainingCheckpoint(folder));
        }
        unsupported
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, family: &str) -> Model {
        let mut model = Model::default();
        model.kind = Kind::Checkpoint;
        model.family = family.into();
        model.name = name.into();
        model.path = Some(name.into());
        model.bytes = 200;
        model.modified_ms = Some(10);
        model.sha256 = "ac".repeat(32);
        model
    }

    #[test]
    fn create_selection_can_be_pinned_or_explicitly_reset() {
        let mut t = Training::default();
        let a = model("A.safetensors", "SD 1.5");
        let b = model("B.safetensors", "Illustrious");
        sync(&mut t, Some(&a), a.path.as_deref().unwrap());
        assert_eq!(t.base, "sd15");
        assert_eq!(t.checkpoint, a.path);
        assert_eq!(t.checkpoint, t.sample_model);
        sync(&mut t, Some(&b), b.path.as_deref().unwrap());
        assert_eq!(t.base, "sdxl");
        assert_eq!(t.checkpoint, b.path);
        assert_eq!(t.checkpoint_sha256.as_ref(), Some(&b.sha256));
        assert_eq!(t.checkpoint_stamp.as_ref().unwrap().modified_ms, 10);
        select(&mut t, "sdxl", Some(&b), false);
        t.resume = Some("style-sdxl-step1.safetensors".into());
        sync(&mut t, Some(&a), a.path.as_deref().unwrap());
        assert_eq!(t.checkpoint, b.path);
        assert!(t.resume.is_some());
        select(&mut t, "sdxl", None, false);
        sync(&mut t, Some(&a), a.path.as_deref().unwrap());
        assert!(
            t.checkpoint.is_none() && t.checkpoint_sha256.is_none() && t.checkpoint_stamp.is_none()
        );
        assert!(t.sample_model.is_none() && t.resume.is_none());
    }

    #[test]
    fn unsupported_or_missing_create_base_never_selects_stock() {
        let mut t = Training::default();
        let mut m = model("wrong.gguf", "SDXL 1.0");
        assert!(!local(&m));
        m.path = Some("other.safetensors".into());
        m.kind = Kind::Lora;
        assert!(!local(&m));
        m.kind = Kind::Checkpoint;
        m.family = "Flux.1 D".into();
        assert!(!local(&m));
        sync(&mut t, Some(&m), m.path.as_deref().unwrap());
        assert_eq!(t.checkpoint, m.path);
        let missing = Path::new("offline.safetensors");
        sync(&mut t, None, missing);
        assert_eq!(t.checkpoint.as_deref(), Some(missing));
        sync(&mut t, None, Path::new(""));
        assert_eq!(t.checkpoint.as_deref(), Some(missing));
        assert!(!t.follow_create);
    }

    #[test]
    fn queued_base_and_comparison_stay_independent_of_next_selection() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let mut app = Studio::new(
            &Context::default(),
            root.path().into(),
            std::time::Instant::now(),
        )?;
        let a = model("A.safetensors", "SDXL");
        let b = model("B.safetensors", "Pony");
        sync(&mut app.s.training, Some(&a), a.path.as_deref().unwrap());
        app.s.training.sample_model = b.path.clone();
        app.enqueue(Task::Train(Box::new(app.s.training.clone())));
        sync(&mut app.s.training, Some(&b), b.path.as_deref().unwrap());
        assert_eq!(app.s.training.checkpoint, b.path);
        let Task::Train(saved) = &app.s.jobs.last().unwrap().task else {
            panic!("missing job")
        };
        assert!(!saved.follow_create);
        assert_eq!(saved.checkpoint, a.path);
        assert_eq!(saved.sample_model, b.path);
        app.stage_test(
            "sdxl",
            saved.checkpoint.clone(),
            "test".into(),
            "lora.safetensors".into(),
        );
        assert_eq!(Some(app.s.gen_settings.model.clone()), a.path);
        Ok(())
    }
}
