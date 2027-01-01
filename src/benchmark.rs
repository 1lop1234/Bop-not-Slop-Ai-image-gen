//! Optional local comparison for Create. Only an explicit click changes settings.
use crate::{
    app::Studio,
    sky::{PANEL, accent, short},
    ui::{card, filename, hint, primary, row, rule, title},
};
use anyhow::{Result, ensure};
use bop_not_slop::{
    generation::{Generation, persistent},
    runtime::{self, Status},
};
use eframe::egui::*;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const SIDE: u32 = 256;
const PASSES: usize = 3; // One warmup and two measured renders per setting.

#[derive(Clone, PartialEq)]
struct Plan {
    image: Generation,
    renderer: PathBuf,
    alternate: u32,
}

impl Plan {
    fn new(current: &Generation, renderer: &Path, available: u32) -> Self {
        // Copy only model dependencies and device controls. Even a restored
        // recipe cannot inject prompts, an init image, adapters or effects.
        let image = Generation {
            model: current.model.clone(),
            split_model: current.split_model,
            vae: current.vae.clone(),
            clip_l: current.clip_l.clone(),
            clip_g: current.clip_g.clone(),
            t5xxl: current.t5xxl.clone(),
            llm: current.llm.clone(),
            backend: current.backend.clone(),
            threads: current.threads,
            vram_gb: current.vram_gb,
            low_memory: current.low_memory,
            prompt: "A blue ceramic vase in morning light".into(),
            seed: 42,
            width: SIDE,
            height: SIDE,
            steps: 1,
            cfg: 1.,
            ..Default::default()
        };
        let alternate = if current.threads == 0 {
            available.clamp(1, 512)
        } else {
            0
        };
        Self {
            image,
            renderer: renderer.into(),
            alternate,
        }
    }

    fn run(&self, root: &Path, control: &Control) -> Result<Measurements> {
        let dir = tempfile::Builder::new()
            .prefix(".speed-")
            .tempdir_in(root)?;
        let engines = root.join("engines");
        // Start both configurations from the same state, with their own
        // warmup. Measure end-to-end latency, including PNG validation.
        let result = self.compare(control, |settings, index| {
            if index.is_multiple_of(PASSES) {
                persistent::release();
            }
            let path = dir.path().join(format!("test-{index}.png"));
            let start = Instant::now();
            runtime::render(
                settings,
                &self.renderer,
                &engines,
                &path,
                &control.cancel,
                &mut |_, _| {},
            )?;
            Ok(start.elapsed().as_secs_f64())
        });
        persistent::release();
        result
    }

    fn compare(
        &self,
        control: &Control,
        mut render: impl FnMut(&Generation, usize) -> Result<f64>,
    ) -> Result<Measurements> {
        let mut image = self.image.clone();
        let mut samples = [[0.; PASSES - 1]; 2];
        for (group, threads) in [self.image.threads, self.alternate].into_iter().enumerate() {
            image.threads = threads;
            for pass in 0..PASSES {
                ensure!(!control.cancel.load(Relaxed), "Canceled");
                let index = group * PASSES + pass;
                let elapsed = render(&image, index)?;
                if pass > 0 {
                    samples[group][pass - 1] = elapsed;
                }
                control.completed.store(index + 1, Relaxed);
            }
        }
        Ok(Measurements(samples))
    }
}

struct Measurements([[f64; PASSES - 1]; 2]);

impl Measurements {
    fn average(&self, i: usize) -> f64 {
        self.0[i].iter().sum::<f64>() / (PASSES - 1) as f64
    }

    fn clearly_faster(&self, i: usize) -> bool {
        // Avoid recommending a change from a small or inconsistent gap.
        self.0[i].iter().zip(&self.0[1 - i]).all(|(a, b)| a < b)
            && self.average(i) <= self.average(1 - i) * 0.9
    }
}

#[derive(Default)]
struct Control {
    cancel: AtomicBool,
    completed: AtomicUsize,
}

struct Running {
    control: Arc<Control>,
    worker: JoinHandle<Result<Measurements>>,
}

#[derive(Default)]
pub(crate) struct Benchmark {
    available: OnceLock<u32>,
    plan: Option<Plan>,
    running: Option<Running>,
    result: Option<Result<Measurements>>,
}

impl Benchmark {
    #[cfg(test)]
    pub(crate) fn test_parallelism(&self, threads: u32) {
        self.available.set(threads).unwrap();
    }

    pub(crate) fn is_open(&self) -> bool {
        self.plan.is_some()
    }
    pub(crate) fn busy(&self) -> bool {
        self.running.is_some()
    }
    pub(crate) fn shutdown(&mut self) {
        if let Some(test) = self.running.take() {
            test.control.cancel.store(true, Relaxed);
            let _ = test.worker.join();
        }
        self.plan = None;
        self.result = None;
    }

    fn parallelism(&self) -> u32 {
        *self
            .available
            .get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get() as u32))
    }

    fn start(&mut self, plan: Plan, root: PathBuf) {
        let control = Arc::new(Control::default());
        let progress = control.clone();
        self.result = None;
        match thread::Builder::new()
            .name("image-speed".into())
            .spawn(move || plan.run(&root, &progress))
        {
            Ok(worker) => self.running = Some(Running { control, worker }),
            Err(e) => self.result = Some(Err(e.into())),
        }
    }

    fn poll(&mut self, ctx: &Context) {
        if let Some(active) = &self.running {
            if !active.worker.is_finished() {
                ctx.request_repaint_after(Duration::from_millis(120));
                return;
            }
            let active = self.running.take().unwrap();
            let result = active
                .worker
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("Speed test stopped unexpectedly.")));
            if active.control.cancel.load(Relaxed) {
                self.plan = None;
            } else {
                self.result = Some(result);
            }
            ctx.request_repaint();
        }
    }
}

fn threads(n: u32) -> String {
    if n == 0 {
        "Engine default".into()
    } else {
        format!("{n} CPU threads")
    }
}

impl Studio {
    pub(crate) fn speed_test_ready(&self) -> bool {
        !self.s.workers.renderer.as_os_str().is_empty()
            && !self.s.gen_settings.model.as_os_str().is_empty()
            && !self
                .anima_requirements()
                .is_some_and(|missing| missing.contains(&true))
            && (!self
                .s
                .gen_settings
                .model
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                || self
                    .checked(crate::app::Slot::Model)
                    .is_some_and(|c| c.size.is_some()))
            && self.benchmark.parallelism() > 1
            && !self.benchmark.busy()
            && self.active.is_none()
            && !self.captions.busy()
            && !self
                .s
                .jobs
                .iter()
                .any(|j| matches!(j.status, Status::Waiting | Status::Running))
    }

    fn speed_plan(&self) -> Plan {
        Plan::new(
            &self.s.gen_settings,
            &self.s.workers.renderer,
            self.benchmark.parallelism(),
        )
    }

    pub(crate) fn speed_test_link(&mut self, ui: &mut Ui) -> bool {
        let ready = self.speed_test_ready() && !self.benchmark.is_open();
        let clicked = ui.add_enabled(ready, Link::new("Test image speed"))
            .on_hover_text("Compare CPU thread settings with the current model. You decide whether to apply a change.")
            .on_disabled_hover_text("Choose a base model in Create and an image engine in Setup, then finish pending jobs. Requires at least two CPU threads.")
            .clicked();
        if clicked {
            self.s.speed_offer_seen = true;
            self.mark_changed();
            self.live.cancel();
            self.benchmark.plan = Some(self.speed_plan());
            self.benchmark.result = None;
        }
        clicked
    }

    pub(crate) fn speed_test_dialog(&mut self, ctx: &Context) {
        self.benchmark.poll(ctx);
        let Some(plan) = self.benchmark.plan.as_ref() else {
            return;
        };
        let color = accent(self.s.view.theme);
        let ready = self.speed_test_ready() && !self.live.busy() && *plan == self.speed_plan();
        let mut run = false;
        let mut apply = false;
        let dialog = Modal::new(Id::new("speed-test")).frame(card().fill(PANEL).inner_margin(22));
        let response = dialog.show(ctx, |ui| {
            ui.set_width(356.);
            title(ui, "Image speed test");
            hint(ui, format!("{}  ·  {}", short(&filename(&plan.image.model), 32), plan.image.backend));
            let current = threads(plan.image.threads);
            let alternate = threads(plan.alternate);
            rule(ui);
            if let Some(active) = &self.benchmark.running {
                let done = active.control.completed.load(Relaxed);
                let total = PASSES * 2;
                let label = if done < PASSES { &current } else { &alternate };
                ui.label(label);
                ui.add(ProgressBar::new(done as f32 / total as f32).text(format!("{} / {total}", (done + 1).min(total))));
                let canceling = active.control.cancel.load(Relaxed);
                if ui.add_enabled(!canceling, Button::new(if canceling { "Canceling…" } else { "Cancel" })).clicked() {
                    active.control.cancel.store(true, Relaxed);
                }
                return;
            }
            match &self.benchmark.result {
                Some(Ok(times)) => {
                    row(ui, &format!("Current · {current}"), &format!("{:.2} s", times.average(0)));
                    row(ui, &alternate, &format!("{:.2} s", times.average(1)));
                    hint(ui, "Average of two 256 × 256 drafts per setting after warmup.");
                    if times.clearly_faster(1) {
                        ui.colored_label(color, format!("{alternate} was faster in this test."));
                        if ready {
                            let choice = if plan.alternate == 0 {
                                "Use engine default in Create".to_owned()
                            } else {
                                format!("Use {alternate} in Create")
                            };
                            apply = primary(ui, &choice, color)
                                .on_hover_text("Changes only the CPU thread setting in Create. Restore 0 for automatic selection.")
                                .clicked();
                        }
                    } else {
                        hint(ui, if times.clearly_faster(0) { "Your current setting was faster." } else { "No clear winner. Keep your current setting." });
                    }
                }
                Some(Err(e)) => {
                    let reason = format!("{e:#}");
                    ui.colored_label(Color32::LIGHT_RED, short(&reason, 145)).on_hover_text(reason);
                }
                None => {
                    row(ui, "Current", &current);
                    row(ui, "Compare", &alternate);
                    hint(ui, "Six temporary 256 × 256 drafts with a fixed prompt and seed. May take several minutes.");
                    hint(ui, "Measures one-step image speed only. Full renders and training can differ.");
                }
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(ready, Button::new(if self.benchmark.result.is_some() { "Run again" } else { "Run test" }))
                    .on_disabled_hover_text("Wait for other work to finish. Reopen the test if your model or device settings changed.").clicked() {
                    run = true;
                }
                if ui.button("Close").clicked() { ui.close(); }
            });
        });
        if response.should_close() {
            if let Some(active) = &self.benchmark.running {
                active.control.cancel.store(true, Relaxed);
            } else {
                self.benchmark.shutdown();
            }
        } else if apply && ready {
            self.s.gen_settings.threads = plan.alternate;
            self.benchmark.shutdown();
            self.save_state();
        } else if run && ready {
            self.benchmark.start(plan.clone(), self.root.clone());
            ctx.request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bop_not_slop::generation::Lora;

    fn fixture() -> Plan {
        let current = Generation {
            prompt: "private prompt".into(),
            negative: "private negative".into(),
            seed: 123,
            loras: vec![Lora::default()],
            init: Some("private.jpg".into()),
            mask: Some("mask.png".into()),
            split_model: true,
            model: "model.gguf".into(),
            vae: Some("vae.safetensors".into()),
            clip_l: Some("clip.safetensors".into()),
            backend: "vulkan0".into(),
            low_memory: true,
            vram_gb: 4,
            ..Default::default()
        };
        Plan::new(&current, Path::new("sd-cli"), 6)
    }

    #[test]
    fn isolates_personal_input_and_compares_threads_only() -> Result<()> {
        let plan = fixture();
        let image = &plan.image;
        image.validate()?;
        assert!(image.init.is_none() && image.mask.is_none() && image.loras.is_empty());
        assert!(!image.prompt.contains("private") && image.negative.is_empty() && image.seed == 42);
        assert!(image.split_model && image.vae.is_some() && image.clip_l.is_some());
        assert!(image.low_memory && image.vram_gb == 4 && image.backend == "vulkan0");
        let control = Control::default();
        let times = plan.compare(&control, |g, index| {
            let mut expected = image.clone();
            expected.threads = if index < 3 { 0 } else { 6 };
            assert_eq!(&expected, g);
            Ok([100., 4., 4.5, 1., 2., 2.5][index])
        })?;
        assert_eq!(times.average(0), 4.25);
        assert_eq!(times.average(1), 2.25);
        assert!(times.clearly_faster(1));
        assert_eq!(control.completed.load(Relaxed), 6);
        Ok(())
    }

    #[test]
    fn rejects_inconsistent_results_and_stops_between_samples() {
        for times in [[[1., 1.], [0.95, 0.95]], [[1., 1.], [0.5, 1.1]]] {
            assert!(!Measurements(times).clearly_faster(1));
        }
        let plan = fixture();
        let control = Control::default();
        let result = plan.compare(&control, |_, i| {
            assert_eq!(i, 0);
            control.cancel.store(true, Relaxed);
            Ok(1.)
        });
        assert!(result.is_err());
        assert_eq!(control.completed.load(Relaxed), 1);
    }

    #[test]
    fn applying_is_explicit_and_only_changes_threads() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, temp.path().into(), Instant::now())?;
        ctx.style_mut(|style| style.animation_time = 0.);
        app.benchmark.available.set(4).unwrap();
        assert!(!app.speed_test_ready());
        app.s.workers.renderer = "sd-cli".into();
        app.s.gen_settings.model = "example.gguf".into();
        app.s.gen_settings.prompt = "user prompt".into();
        assert!(app.speed_test_ready());
        let mut expected = app.s.gen_settings.clone();
        let draw = |app: &mut Studio, click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900., 620.))),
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
            let output = ctx.run(input, |ctx| {
                CentralPanel::default().show(ctx, |ui| app.speed_test_link(ui));
                app.speed_test_dialog(ctx);
            });
            output
                .shapes
                .into_iter()
                .filter_map(|shape| match shape.shape {
                    Shape::Text(t) => {
                        Some((t.galley.text().to_owned(), t.pos + t.galley.size() / 2.))
                    }
                    _ => None,
                })
                .collect::<std::collections::HashMap<_, _>>()
        };
        let link = draw(&mut app, None)["Test image speed"];
        draw(&mut app, Some(link));
        assert!(app.benchmark.is_open() && !app.benchmark.busy());
        app.benchmark.result = Some(Ok(Measurements([[1., 1.], [0.5, 0.5]])));
        draw(&mut app, None);
        let button = draw(&mut app, None)["Use 4 CPU threads in Create"];
        assert_eq!(app.s.gen_settings, expected);
        draw(&mut app, Some(button));
        expected.threads = 4;
        assert_eq!(app.s.gen_settings, expected);
        assert!(!app.benchmark.is_open());
        Ok(())
    }

    #[test]
    #[ignore = "Needs BOP_SD_CLI and BOP_SDXS. Temporary images only, no downloads."]
    fn local_speed_comparison() -> Result<()> {
        let root = tempfile::tempdir()?;
        let g = Generation {
            model: std::env::var("BOP_SDXS")?.into(),
            backend: "cpu".into(),
            ..Default::default()
        };
        let plan = Plan::new(&g, Path::new(&std::env::var("BOP_SD_CLI")?), 2);
        let control = Control::default();
        let result = plan.run(root.path(), &control)?;
        assert_eq!(control.completed.load(Relaxed), 6);
        assert!(result.0.iter().flatten().all(|&s| s > 0.));
        assert_eq!(std::fs::read_dir(root.path())?.count(), 0);
        eprintln!(
            "Draft times in seconds, default vs 2 CPU threads: {:?}",
            result.0
        );
        Ok(())
    }
}
