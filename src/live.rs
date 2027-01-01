//! Local draft images. The preview owns its output and never creates a history item.
use crate::{
    app::{self, Page, Studio},
    presets,
    sky::{MUTED, accent},
    ui::{picture, strong},
};
use anyhow::Result;
use bop_not_slop::{generation::Generation, runtime};
use eframe::egui::*;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    time::{Duration, Instant},
};

const SETTLE: Duration = Duration::from_millis(450);

#[derive(Clone, PartialEq)]
struct Draft {
    settings: Generation,
    renderer: PathBuf,
}

struct Flight {
    cancel: Arc<AtomicBool>,
    result: Receiver<Result<ColorImage>>,
}
impl Drop for Flight {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub struct Live {
    enabled: bool,
    boosted: bool,
    request: Option<Draft>,
    due: Option<Instant>,
    active: Option<Flight>,
    image: Option<TextureHandle>,
    error: Option<String>,
}

impl Live {
    pub(crate) fn busy(&self) -> bool {
        self.active.is_some()
    }
    fn change(&mut self, request: Option<Draft>, now: Instant) {
        if self.request == request {
            return;
        }
        if let Some(active) = &self.active {
            active.cancel.store(true, Ordering::Relaxed);
        }
        self.image = None;
        self.error = None;
        self.due = request.as_ref().map(|_| now + SETTLE);
        self.request = request;
    }
    /// Yield the device for the foreground queue. Re-enable explicitly to
    /// avoid replacing a completed final render with an unsolicited preview.
    pub fn cancel(&mut self) {
        self.enabled = false;
        self.change(None, Instant::now());
    }
    pub fn shutdown(&mut self) {
        self.cancel();
        if let Some(active) = self.active.take() {
            let _ = active.result.recv_timeout(Duration::from_millis(500));
        }
    }
    fn poll(&mut self, ctx: &Context) {
        let Some(active) = &self.active else {
            return;
        };
        let outcome = match active.result.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(180));
                return;
            }
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("Preview worker exited")),
        };
        // Never accept late pixels, even if the new prompt equals an older one.
        if !active.cancel.load(Ordering::Relaxed) && self.enabled {
            match outcome {
                Ok(image) => {
                    self.image = Some(ctx.load_texture("Live draft", image, TextureOptions::LINEAR))
                }
                Err(e) => self.error = Some(format!("{e:#}")),
            }
        }
        self.active = None;
    }
    fn launch(&mut self, ctx: &Context, root: PathBuf) {
        if self.active.is_some() {
            return;
        }
        let (Some(when), Some(request)) = (self.due, self.request.as_ref()) else {
            return;
        };
        let wait = when.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            ctx.request_repaint_after(wait);
            return;
        }
        self.due = None;
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.active = Some(Flight {
            cancel: cancel.clone(),
            result: rx,
        });
        ctx.request_repaint_after(Duration::from_millis(180));
        let draft = request.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = (|| {
                let folder = tempfile::Builder::new()
                    .prefix(".live-")
                    .tempdir_in(&root)?;
                let png = folder.path().join("preview.png");
                runtime::render(
                    &draft.settings,
                    &draft.renderer,
                    &root.join("engines"),
                    &png,
                    &cancel,
                    &mut |_, _| {},
                )?;
                app::decode(Some(png), None, 768)
            })();
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }
}

impl Studio {
    fn preview_blocked(&self) -> bool {
        self.s.page != Page::Create
            || self.benchmark.is_open()
            || self.active.is_some()
            || self.captions.busy()
            || self
                .s
                .jobs
                .iter()
                .rev()
                .any(|j| j.status == runtime::Status::Waiting)
    }
    pub fn live_tick(&mut self) {
        if self.live.enabled && self.preview_blocked() {
            self.live.cancel();
        }
        self.live.poll(&self.ctx);
    }
    /// Called after editing controls, so changed settings invalidate a pending
    /// texture in the very frame the user edits a prompt or a LoRA weight.
    pub fn live_canvas(&mut self, ui: &mut Ui) -> bool {
        let g = &self.s.gen_settings;
        let c = accent(self.s.view.theme);
        let base = self
            .models
            .iter()
            .find(|m| m.path.as_ref() == Some(&g.model));
        let family = base.map_or("", |model| model.family.as_str());
        let supported = presets::supports(g, family) && !g.effects.control && g.character.is_none();
        let busy = self.preview_blocked();
        let ready = !busy && supported && !self.s.workers.renderer.as_os_str().is_empty();
        let help = if busy {
            "Preview pauses while another job runs."
        } else if g.character.is_some() {
            "Character reference is available in Generate. Remove the profile to use Live Canvas."
        } else if g.effects.control {
            "Use Generate with ControlNet. Live drafts cannot preview guide images."
        } else if !supported {
            "Choose a recognized SD, SDXL or SDXS text-to-image checkpoint."
        } else {
            "Choose a renderer in Setup."
        };
        if !ready {
            self.live.cancel();
        }
        ui.horizontal_wrapped(|ui|{
            ui.add_enabled(ready,Checkbox::new(&mut self.live.enabled,"Live Canvas"))
                .on_hover_text("After a short pause, render a temporary draft. Generate stops previews and uses the full settings.")
                .on_disabled_hover_text(help);
            if self.live.enabled{
                ui.label(RichText::new("Draft only").color(c)).on_hover_text("A smaller, faster preview may differ from the final render. Drafts are not saved to History.");
            }
        });
        if !self.live.enabled {
            self.live.cancel();
            return false;
        }
        let mut acceleration = None;
        if let Some(w) = bop_not_slop::generation::lcm_weight(family) {
            let path = self.s.jobs.iter().rev().find_map(|j| {
                if j.status == runtime::Status::Done
                    && matches!(&j.task,runtime::Task::Weight(name) if name == &w.name)
                {
                    j.output.as_deref()
                } else {
                    None
                }
            });
            if let Some(path) = path {
                ui.checkbox(&mut self.live.boosted,"LCM · 4 steps")
                    .on_hover_text("Use a matching acceleration LoRA at CFG 1 for drafts only. Prompt response and fine detail may change.");
                if self.live.boosted {
                    acceleration = Some(path);
                }
            } else {
                let mut download = false;
                ui.horizontal_wrapped(|ui|{
                    crate::icons::external_link(ui, "LCM · OpenRAIL++", &w.source);
                    download=ui.small_button(format!("Get · {}",crate::ui::bytes(w.bytes)))
                        .on_hover_text("Optional four-step preview adapter for this family. Check the model terms first.").clicked();
                });
                if download {
                    self.enqueue(runtime::Task::Weight(w.name));
                    return true;
                }
            }
        }
        let mismatch = base.is_some_and(|m| {
            g.loras.iter().filter(|l| l.weight != 0.).any(|l| {
                self.models
                    .iter()
                    .find(|a| a.path.as_ref() == Some(&l.path))
                    .is_some_and(|a| self.needs_lora_review(a, m))
            })
        });
        let request = if mismatch {
            None
        } else {
            presets::preview(g, family).and_then(|mut p| {
                if let Some(path) = acceleration
                    && !presets::accelerate(&mut p, path)
                {
                    return None;
                }
                Some(p)
            })
        }
        .map(|settings| Draft {
            settings,
            renderer: self.s.workers.renderer.clone(),
        });
        self.live.change(request, Instant::now());
        self.live.launch(&self.ctx, self.root.clone());
        if let Some(t) = self.live.image.as_ref() {
            picture(
                ui,
                t,
                vec2(ui.available_width(), (ui.available_height() - 39.).max(18.)),
            );
            let [w, h] = t.size();
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(MUTED, format!("{w} × {h}"));
                if ui.button("Generate final").clicked() {
                    self.submit();
                }
            });
        } else if let Some(problem) = self.live.error.clone() {
            ui.add(Label::new(RichText::new(&problem).color(Color32::LIGHT_RED)).truncate())
                .on_hover_text(&problem);
            if ui.button("Retry preview").clicked() {
                self.live.change(None, Instant::now());
                self.ctx.request_repaint();
            }
        } else {
            let label = if mismatch {
                "Review LoRA · Try anyway in Create"
            } else if self.live.request.is_none() && g.prompt.trim().is_empty() {
                "Enter a prompt"
            } else if self.live.request.is_none() {
                "Review preview settings"
            } else if self.live.due.is_some() {
                "Waiting for edits…"
            } else {
                "Rendering draft…"
            };
            let center = ui.available_rect_before_wrap().center();
            self.sky
                .orbit(ui, center - vec2(0., 34.), 36., c, self.s.view.reduced);
            ui.painter().text(
                center + vec2(0., 32.),
                Align2::CENTER_CENTER,
                label,
                strong(16.),
                MUTED,
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn draft(prompt: &str) -> Draft {
        Draft {
            settings: Generation {
                prompt: prompt.into(),
                ..Default::default()
            },
            renderer: "sd-cli".into(),
        }
    }
    #[test]
    #[ignore = "Real BOP_SD_CLI and BOP_SDXS required"]
    fn real_draft_leaves_no_file() -> Result<()> {
        let root = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut live = Live {
            enabled: true,
            ..Default::default()
        };
        let mut request = draft("a sailboat at dawn");
        request.settings.model = std::env::var("BOP_SDXS")?.into();
        request.renderer = std::env::var("BOP_SD_CLI")?.into();
        request.settings.sdxs_defaults();
        request.settings.width = 256;
        request.settings.height = 256;
        request.settings.threads = 2;
        let now = Instant::now();
        live.change(Some(request), now - SETTLE);
        live.launch(&ctx, root.path().into());
        while live.active.is_some() {
            std::thread::sleep(Duration::from_millis(20));
            live.poll(&ctx);
            anyhow::ensure!(now.elapsed() < Duration::from_secs(90), "Timed out");
        }
        anyhow::ensure!(live.error.is_none(), "{:?}", live.error);
        assert_eq!(live.image.as_ref().unwrap().size(), [256, 256]);
        assert!(std::fs::read_dir(root.path())?.next().is_none());
        live.shutdown();
        assert!(live.image.is_none());
        Ok(())
    }

    #[test]
    fn debounce_restarts_only_for_changes() {
        let mut live = Live::default();
        let now = Instant::now();
        let later = now + Duration::from_millis(100);
        live.change(Some(draft("a")), now);
        live.change(Some(draft("a")), later);
        assert_eq!(live.due, Some(now + SETTLE));
        live.change(Some(draft("b")), later);
        assert_eq!(live.due, Some(later + SETTLE));
        live.cancel();
        assert!(live.request.is_none() && live.due.is_none());
    }
    #[test]
    fn canceled_response_does_not_replace_newer_draft() {
        let mut live = Live {
            enabled: true,
            ..Default::default()
        };
        let now = Instant::now();
        live.change(Some(draft("a")), now);
        let (tx, result) = mpsc::channel();
        let flag = Arc::new(AtomicBool::new(false));
        live.active = Some(Flight {
            result,
            cancel: flag.clone(),
        });
        live.change(Some(draft("b")), now);
        live.change(Some(draft("a")), now);
        assert!(flag.load(Ordering::Relaxed));
        tx.send(Ok(ColorImage::filled([1, 1], Color32::RED)))
            .unwrap();
        live.poll(&Context::default());
        assert!(live.active.is_none() && live.image.is_none() && live.error.is_none());
        assert!(live.due.is_some());
    }
}
