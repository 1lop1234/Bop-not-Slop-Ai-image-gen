//! Library changes take effect only after the user confirms a specific
//! file, and only after the OS accepts any requested move to trash.
use super::*;
use anyhow::{bail, ensure};
use std::sync::Arc;

pub(super) struct Removal {
    model: Model,
    pub(super) pending: bool,
}

fn check_file(m: &Model) -> Result<()> {
    let path = m.path.as_deref().context("Missing model path.")?;
    ensure!(
        path.is_absolute()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors")
                    || ext.eq_ignore_ascii_case("gguf")),
        "Only local model files can be moved to trash."
    );
    let meta = path
        .symlink_metadata()
        .context("Could not find the file. Reconnect the drive or remove the listing only.")?;
    let modified = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)?
        .as_millis();
    ensure!(
        meta.is_file() && meta.len() == m.bytes && m.modified_ms.map(u128::from) == Some(modified),
        "The file has changed since it was added. Reindex it before deleting."
    );
    Ok(())
}

fn clear(slot: &mut Option<PathBuf>, path: &Path) -> bool {
    if slot.as_deref() == Some(path) {
        *slot = None;
        true
    } else {
        false
    }
}

fn detach(g: &mut Generation, path: &Path) {
    if g.model == path {
        g.model.clear();
        g.character = None;
    }
    g.loras.retain(|l| l.path != path);
    for slot in [
        &mut g.vae,
        &mut g.clip_l,
        &mut g.clip_g,
        &mut g.t5xxl,
        &mut g.llm,
    ] {
        clear(slot, path);
    }
    if g.character.as_ref().is_some_and(|c| c.adapter == path) {
        g.character = None;
    }
    for p in &mut g.effects.passes {
        if clear(&mut p.detector, path) {
            p.enabled = false;
        }
        if clear(&mut p.restore_detector, path) {
            p.restore_face = false;
        }
        if clear(&mut p.checkpoint, path) {
            p.use_checkpoint = false;
        }
        if clear(&mut p.vae, path) {
            p.use_vae = false;
        }
        if clear(&mut p.control_model, path) {
            p.control = "None".into();
        }
        for slot in [&mut p.clip_l, &mut p.clip_g, &mut p.t5xxl] {
            clear(slot, path);
        }
        if p.clip_l.is_none() && p.clip_g.is_none() && p.t5xxl.is_none() {
            p.use_modules = false;
        }
    }
    if !g.effects.passes.iter().any(|p| p.enabled) {
        g.effects.detail = false;
    }
    if clear(&mut g.effects.control_model, path) {
        g.effects.control = false;
    }
    if clear(&mut g.effects.upscaler_model, path) {
        g.effects.upscale = false;
    }
}

impl Studio {
    pub(crate) fn request_model_removal(&mut self, view: &Model) {
        if self.removal.is_some() || view.path.is_none() {
            return;
        }
        if let Some(model) = self
            .models
            .iter()
            .find(|m| m.path == view.path && m.id() == view.id())
        {
            self.removal = Some(Removal {
                model: model.clone(),
                pending: false,
            });
        } else {
            self.error("The Library selection changed. Choose the model again.");
        }
    }

    fn check_removal(&self, model: &Model) -> Result<()> {
        ensure!(
            self.cache_ready && self.index_issue.is_none(),
            "Wait for the library to load and resolve any save errors."
        );
        ensure!(
            self.scans == 0
                && self.browse.is_none()
                && self.transfer.is_none()
                && Arc::strong_count(&self.dialogs) == 1
                && self.starter_install.is_none(),
            "Finish setup, file selection and imports first."
        );
        ensure!(
            !self.live.busy()
                && !self.benchmark.busy()
                && self.active.is_none()
                && !self
                    .s
                    .jobs
                    .iter()
                    .any(|j| matches!(j.status, Status::Waiting | Status::Running)),
            "Finish or cancel queued jobs and previews first."
        );
        if !self.models.iter().any(|m| {
            m.path.is_some()
                && m.path == model.path
                && m.id() == model.id()
                && m.bytes == model.bytes
                && m.modified_ms == model.modified_ms
        }) {
            bail!("The library changed. Choose the model again.");
        }
        Ok(())
    }

    pub(super) fn removal_dialog(&mut self, ctx: &Context) {
        let Some(request) = &self.removal else { return };
        let m = &request.model;
        let Some(path) = m.path.as_deref() else {
            return;
        };
        let mut remove = false;
        let mut trash_file = false;
        let can_remove = self.check_removal(m);
        let modal = Modal::new(Id::new("remove-model"))
            .frame(card().fill(PANEL))
            .show(ctx, |ui| {
                ui.set_width((ctx.screen_rect().width() - 48.).clamp(200., 440.));
                title(ui, "Uninstall model?");
                ui.label(RichText::new(&m.name).strong());
                hint(ui, bytes(m.bytes));
                ScrollArea::vertical().max_height(104.).show(ui, |ui| {
                    ui.add(Label::new(path.to_string_lossy()).wrap().selectable(true));
                });
                if request.pending {
                    ui.spinner();
                    return;
                }
                hint(ui, "Removing the listing keeps the file. Uninstalling moves it to the system trash for every app using this path. Saved images stay.");
                if let Err(e) = &can_remove {
                    ui.colored_label(Color32::LIGHT_RED, e.to_string());
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Cancel").clicked() {
                        ui.close();
                    }
                    remove = ui.add_enabled(can_remove.is_ok(), Button::new("Remove listing only"))
                        .on_hover_text("Keep the file and clear its selection in Create.")
                        .clicked();
                    let action = if cfg!(windows) { "Move to Recycle Bin" } else { "Move to Trash" };
                    let trash = Button::new(RichText::new(action).color(Color32::LIGHT_RED));
                    trash_file = ui.add_enabled(can_remove.is_ok(), trash)
                        .on_hover_text("Move this file to the system trash and remove its listing from Library.")
                        .clicked();
                });
            });
        if request.pending {
            return;
        }
        if can_remove.is_ok() && trash_file {
            let model = m.clone();
            self.removal.as_mut().unwrap().pending = true;
            self.spawn(move || {
                bop_not_slop::generation::persistent::release();
                let result = check_file(&model)
                    .and_then(|_| trash::move_file(model.path.as_deref().unwrap()));
                Ok(Msg::ModelTrashed(result))
            });
        } else if can_remove.is_ok() && remove {
            self.finish_removal(Ok(()));
        } else if modal.should_close() {
            self.removal = None;
        }
    }

    pub(super) fn finish_removal(&mut self, result: Result<()>) {
        let Some(request) = self.removal.take() else {
            return;
        };
        if let Err(e) = result {
            self.error(format!("Could not move the model to trash. {e:#}"));
            return;
        }
        let Some(path) = request.model.path else {
            return;
        };
        // A remote record can still be discovered and installed again.
        // Local records have no meaning without a file. Keep History intact.
        self.models.retain_mut(|m| {
            if m.path.as_ref() != Some(&path) {
                return true;
            }
            self.s.discovery.library.remove(m.id());
            self.s.favorites.remove(m.id());
            if self.s.selected == m.id() {
                self.s.selected.clear();
            }
            m.path = None;
            m.modified_ms = None;
            catalog::SOURCES.contains(&m.source.as_str())
        });
        self.lora_trials
            .retain(|adapter, base| adapter != &path && base != &path);
        detach(&mut self.s.gen_settings, &path);
        if let Some(g) = &mut self.s.snapshot {
            detach(g, &path);
        }
        clear(&mut self.s.detector, &path);
        if request.pending {
            let t = &mut self.s.training;
            if clear(&mut t.checkpoint, &path) {
                t.checkpoint_stamp = None;
                t.checkpoint_sha256 = None;
                t.resume = None;
            }
            clear(&mut t.sample_model, &path);
            clear(&mut t.resume, &path);
        }
        self.live.cancel();
        self.say(if request.pending {
            "Moved to system trash."
        } else {
            "Removed from Library. File kept on disk."
        });
        self.save_state();
        self.persist_index();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(root: &Path) -> Result<(Studio, Model)> {
        let mut app = Studio::new(&Context::default(), root.to_owned(), Instant::now())?;
        super::super::tests::spin(&mut app, |a| a.cache_ready)?;
        let path = root.join("ink.gguf");
        let mut payload = b"GGUF".to_vec();
        payload.extend(3u32.to_le_bytes());
        payload.extend(1u64.to_le_bytes());
        payload.resize(64, 0);
        fs::write(&path, payload)?;
        let model = catalog::scan(&path)?.remove(0);
        app.models.push(model.clone());
        app.use_model(&model);
        app.s.selected = model.id().into();
        app.s.favorites.insert(model.id().into());
        app.s.discovery.library.insert(model.id().into());
        Ok((app, model))
    }

    #[test]
    fn removal_requires_confirmation_and_rejects_busy_or_changed_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (mut app, model) = setup(dir.path())?;
        app.request_model_removal(&model);
        assert!(app.removal.is_some() && app.models.len() == 1);
        let path = model.path.as_ref().unwrap();
        check_file(&model)?;
        app.check_removal(&model)?;
        app.s.jobs.push(Job::new(
            Task::Generate(Box::new(app.s.gen_settings.clone()), None),
            &[],
        ));
        assert!(app.check_removal(&model).is_err());
        app.s.jobs[0].status = Status::Done;
        app.check_removal(&model)?;
        fs::write(path, b"replaced outside BNO")?;
        assert!(check_file(&model).is_err());
        app.finish_removal(Err(anyhow::anyhow!("OS declined")));
        assert!(app.failed && app.models[0].path == model.path);
        assert!(app.s.favorites.contains(model.id()));
        assert_eq!(fs::read(path)?, b"replaced outside BNO");
        Ok(())
    }

    #[test]
    fn removing_local_entry_preserves_disk_history_and_projects_on_reopen() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (mut app, model) = setup(dir.path())?;
        let path = model.path.clone().unwrap();
        app.s.training.checkpoint = Some(path.clone());
        let mut job = Job::new(
            Task::Generate(Box::new(app.s.gen_settings.clone()), None),
            &[],
        );
        job.status = Status::Done;
        app.s.jobs.push(job);
        app.request_model_removal(&model);
        app.finish_removal(Ok(()));
        assert!(app.models.is_empty() && app.s.gen_settings.model.as_os_str().is_empty());
        assert!(
            !app.s.discovery.library.contains(model.id()) && !app.s.favorites.contains(model.id())
        );
        drop(app);
        let mut reopened = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        super::super::tests::spin(&mut reopened, |a| a.cache_ready)?;
        assert!(reopened.models.is_empty() && path.is_file());
        assert!(matches!(&reopened.s.jobs[0].task, Task::Generate(g,_) if g.model==path));
        assert_eq!(reopened.s.training.checkpoint.as_ref(), Some(&path));
        Ok(())
    }

    #[test]
    fn removed_remote_lora_is_discoverable_without_a_stale_local_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (mut app, mut model) = setup(dir.path())?;
        model.kind = Kind::Lora;
        model.source = "Civitai".into();
        model.sha256 = "f".repeat(64);
        model.url = "https://civitai.com/models/1?modelVersionId=2".into();
        let path = model.path.clone().unwrap();
        app.models[0] = model.clone();
        app.use_model(&model);
        app.lora_trials.insert(path.clone(), path.clone());
        app.request_model_removal(&model);
        app.removal.as_mut().unwrap().pending = true;
        app.finish_removal(Ok(()));
        assert!(app.s.gen_settings.loras.is_empty() && app.lora_trials.is_empty());
        assert_eq!(app.models[0].url, model.url);
        assert_eq!(app.models[0].sha256, model.sha256);
        assert!(app.models[0].path.is_none() && app.models[0].modified_ms.is_none());
        Ok(())
    }
}
