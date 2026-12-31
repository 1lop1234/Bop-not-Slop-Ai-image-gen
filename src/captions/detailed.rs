use super::*;
use bop_not_slop::vision::{Vision, valid_text};

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum Engine {
    #[default]
    Fast,
    Detail,
    Hybrid,
}

impl Engine {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Fast => "WD14",
            Self::Detail => "Detailed",
            Self::Hybrid => "Hybrid",
        }
    }
    pub(super) fn needs_tags(self) -> bool {
        self != Self::Detail
    }
}

pub(super) fn describe(
    path: &Path,
    root: &Path,
    goal: Goal,
    session: &mut Option<Vision>,
    cancel: &AtomicBool,
) -> anyhow::Result<String> {
    let (key, _) = cached(path, root, cancel)?;
    let dir = root
        .join("tags/smolvlm-72e9860-b13845-v1")
        .join(goal.label())
        .join(format!(
            "{:x}",
            Sha256::digest(vision::prompt(goal).as_bytes())
        ));
    let cache = dir.join(key.file_name().expect("digest has filename"));
    if cache
        .symlink_metadata()
        .is_ok_and(|m| m.is_file() && m.len() < 8192)
        && let Ok(raw) = std::fs::read(&cache)
        && let Ok(text) = serde_json::from_slice::<String>(&raw)
        && valid_text(&text)
    {
        return Ok(text);
    }
    if session.is_none() {
        *session = Some(Vision::open(root, cancel)?);
    }
    let result = session.as_ref().unwrap().describe(path, goal, cancel)?;
    if std::fs::create_dir_all(&dir).is_ok()
        && let Ok(bytes) = serde_json::to_vec(&result)
    {
        let _ = atomic_bytes(&cache, &bytes);
    }
    Ok(result)
}

impl CaptionStudio {
    pub(super) fn engines(
        &mut self,
        ui: &mut Ui,
        wd14: bool,
        vision: bool,
        goal: Goal,
    ) -> Option<Task> {
        let mut task = None;
        ui.menu_button(self.engine.label(),|ui|{
            ui.set_width(260.);
            for (engine,hover) in [
                (Engine::Fast,"Local WD14 tags. Adjust thresholds and roles under Tag rules."),
                (Engine::Detail,"SmolVLM describes each image locally. Review suggestions for mistakes."),
                (Engine::Hybrid,"Combine the local description with WD14 tags marked Describe. Tag rules affect tags only."),
            ]{
                ui.selectable_value(&mut self.engine,engine,engine.label()).on_hover_text(hover);
            }
            if self.engine!=Engine::Fast {
                ui.label(format!("{} · SmolVLM",goal.label())).on_hover_text(vision::prompt(goal));
                external_link(ui,"SmolVLM · Apache 2.0",vision::MODEL_CARD);
                external_link(ui,"llama.cpp · MIT",vision::ENGINE_PAGE);
                if !vision && tagger::SUPPORTED && ui.button(format!("Download · {} MB",vision::DOWNLOAD_MB)).clicked(){task=Some(Task::Vision);}
            }
            if self.engine.needs_tags() && !wd14 && tagger::SUPPORTED {
                external_link(ui,"WD14 · Apache 2.0","https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2");
                if ui.button(format!("Get WD14 · {} MB",tagger::DOWNLOAD_MB)).clicked(){task=Some(Task::Tagger);}
            }
            if !tagger::SUPPORTED {hint(ui,"Vision captions need Windows or Linux x64.");}
            if task.is_some(){ui.close();}
        }).response.on_hover_text("Select a local captioning model");
        task
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vision_suggestions_follow_goal_and_keep_existing_captions() {
        let mut project = Training {
            goal: Goal::Character,
            ..Default::default()
        };
        let mut studio = CaptionStudio {
            engine: Engine::Detail,
            ..Default::default()
        };
        let mut samples = Vec::new();
        for i in 0..3 {
            let path = PathBuf::from(format!("{i}.png"));
            studio.details.insert(
                path.clone(),
                (Goal::Character, "A person on a bike.".into()),
            );
            studio.results.insert(
                path.clone(),
                vec![("black hair".into(), 0.9), ("bicycle".into(), 0.93)],
            );
            samples.push(Sample {
                path,
                caption: (i == 1).then(|| "manual".to_owned()),
                width: 96,
                height: 96,
            });
        }
        assert!(
            studio
                .suggested(Goal::Style, &samples[0].path, "")
                .is_empty()
        );
        assert_eq!(
            studio.suggested(Goal::Character, &samples[0].path, ""),
            "A person on a bike."
        );
        studio.engine = Engine::Hybrid;
        project.excluded.insert(samples[2].path.clone());
        studio.approve_missing(&mut project, &samples);
        assert_eq!(project.edits.len(), 1);
        assert_eq!(
            project.edits[&samples[0].path],
            "A person on a bike.\nbicycle"
        );
        studio.reset();
        assert!(studio.details.is_empty() && studio.engine == Engine::Hybrid);
    }
    #[test]
    fn cached_caption_needs_matching_goal_image_prompt_and_model() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let src = root.join("input.png");
        std::fs::write(&src, b"a")?;
        let cancel = AtomicBool::new(false);
        let (key, _) = cached(&src, root, &cancel)?;
        let dir = root
            .join("tags/smolvlm-72e9860-b13845-v1")
            .join("Style")
            .join(format!(
                "{:x}",
                Sha256::digest(vision::prompt(Goal::Style).as_bytes())
            ));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(key.file_name().unwrap()), br#""A sunny day.""#)?;
        let mut session = None;
        assert_eq!(
            describe(&src, root, Goal::Style, &mut session, &cancel)?,
            "A sunny day."
        );
        assert!(describe(&src, root, Goal::Object, &mut session, &cancel).is_err());
        std::fs::write(&src, b"b")?;
        assert!(describe(&src, root, Goal::Style, &mut session, &cancel).is_err());
        assert!(session.is_none());
        Ok(())
    }
}
