//! The update button owns the network operation. The executable is replaced
//! only once the UI has saved successfully and released the workspace lock.
use super::*;
use bop_not_slop::updates::install::{self, Prepared, Progress};
use std::sync::Arc;

pub(super) struct Transfer {
    progress: Arc<Progress>,
    result: mpsc::Receiver<Result<Prepared>>,
}
impl Drop for Transfer {
    fn drop(&mut self) {
        self.progress.cancel.store(true, Ordering::Relaxed);
    }
}

impl Studio {
    fn busy_for_update(&self) -> bool {
        self.removal.is_some()
            || Arc::strong_count(&self.dialogs) > 1
            || self.browse.is_some()
            || self.variations.is_some()
            || self.index.busy
            || self.index_issue.is_some()
            || self.active.is_some()
            || self.benchmark.busy()
            || self.scans > 0
            || self.captions.busy()
            || self
                .s
                .jobs
                .iter()
                .any(|j| matches!(j.status, Status::Running | Status::Waiting))
    }

    pub(crate) fn update_button(&mut self, ui: &mut Ui) {
        let Some(tag) = self.s.updates.available() else {
            return;
        };
        if !install::SUPPORTED {
            external_link(ui, "Release downloads", bop_not_slop::updates::PAGE);
            return;
        }
        let busy = self.busy_for_update();
        if ui
            .add_enabled(
                !busy && self.transfer.is_none(),
                Button::new("Update and restart"),
            )
            .on_disabled_hover_text(
                "Finish dialogs, exports and jobs first. Resolve any library save error before restarting.",
            )
            .on_hover_text("Download and verify BNO, save this workspace, then reopen the app.")
            .clicked()
        {
            let tag = tag.to_owned();
            let (send, result) = mpsc::channel();
            let progress = Arc::new(Progress::default());
            self.transfer = Some(Transfer {
                progress: progress.clone(),
                result,
            });
            self.live.cancel();
            let ctx = self.ctx.clone();
            thread::spawn(move || {
                let _ = send.send(install::prepare(&tag, &progress));
                ctx.request_repaint();
            });
        }
    }

    fn restart_updated(&mut self, staged: Prepared) -> Result<()> {
        anyhow::ensure!(
            !self.busy_for_update(),
            "Work started. Finish it before updating."
        );
        self.try_save()
            .context("Could not save the workspace. Update stopped.")?;
        self.restart
            .as_ref()
            .context("No restart handler.")?
            .send(staged)
            .map_err(|_| anyhow::anyhow!("Could not schedule a restart."))?;
        self.ctx.send_viewport_cmd(ViewportCommand::Close);
        Ok(())
    }

    pub(super) fn update_dialog(&mut self, ctx: &Context) {
        let Some(transfer) = self.transfer.as_ref() else {
            return;
        };
        let progress = &transfer.progress;
        let done = progress.bytes.load(Ordering::Relaxed);
        let total = progress.total.load(Ordering::Relaxed);
        let canceled = progress.cancel.load(Ordering::Relaxed);
        let response = Modal::new(Id::new("updating"))
            .frame(card().fill(PANEL))
            .show(ctx, |ui| {
                ui.set_width(325.);
                title(
                    ui,
                    if canceled {
                        "Canceling…"
                    } else {
                        "Updating BNO"
                    },
                );
                if total > 0 {
                    ui.add(ProgressBar::new(done as f32 / total as f32).text(format!(
                        "{} / {}",
                        bytes(done),
                        bytes(total)
                    )));
                } else if done > 0 {
                    hint(ui, format!("{} downloaded", bytes(done)));
                } else {
                    hint(ui, "Checking release…");
                }
                if ui.add_enabled(!canceled, Button::new("Cancel")).clicked() {
                    progress.cancel.store(true, Ordering::Relaxed);
                }
            });
        if response.should_close() {
            progress.cancel.store(true, Ordering::Relaxed);
        }
        ctx.request_repaint_after(Duration::from_millis(75));
        let result = match transfer.result.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Disconnected) => Err(anyhow::anyhow!("Download stopped.")),
            Err(mpsc::TryRecvError::Empty) => return,
        };
        let canceled = progress.cancel.load(Ordering::Relaxed);
        self.transfer = None;
        if canceled {
            self.say("Update canceled. Your current version is unchanged.");
        } else if let Err(e) = result.and_then(|staged| self.restart_updated(staged)) {
            self.error(format!("Update stopped. {e:#}"));
        }
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn updating_waits_for_work_and_folder_scans() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        assert!(!app.busy_for_update());
        let open = app.dialogs.clone();
        assert!(app.busy_for_update());
        drop(open);
        assert!(!app.busy_for_update());
        app.scans = 1;
        assert!(app.busy_for_update());
        app.scans = 0;
        app.enqueue(Task::AutoRenderer);
        assert!(app.busy_for_update());
        app.s.jobs[0].status = Status::Cancelled;
        assert!(!app.busy_for_update());
        Ok(())
    }
}
