//! A one-time, nonblocking invitation. Never run the renderer to check readiness.
use super::*;

#[derive(Default)]
pub(super) struct Offer {
    paths: Vec<PathBuf>,
    request: usize,
    ready: Option<bool>,
    retry_after: f64,
    visible_until: Option<f64>,
}

impl Studio {
    pub(super) fn checked_inputs(&mut self, request: usize, ready: bool) {
        if self.offer.request == request {
            self.offer.ready = Some(ready);
        }
    }

    fn inputs_ready(&mut self, now: f64) -> bool {
        let g = &self.s.gen_settings;
        let paths = [&self.s.workers.renderer, &g.model].into_iter().chain(
            [&g.vae, &g.clip_l, &g.clip_g, &g.t5xxl, &g.llm]
                .into_iter()
                .flatten(),
        );
        if paths.clone().ne(self.offer.paths.iter())
            || (self.offer.ready == Some(false) && now >= self.offer.retry_after)
        {
            self.offer.paths = paths.cloned().collect();
            self.offer.request = self.offer.request.wrapping_add(1);
            self.offer.ready = None;
            self.offer.retry_after = now + 60.;
            let request = self.offer.request;
            let files = self.offer.paths.clone();
            self.spawn(move || Ok(Msg::SpeedInputs(request, files.iter().all(|p| p.is_file()))));
        }
        self.offer.ready == Some(true)
    }

    pub(super) fn speed_offer(&mut self, ctx: &Context) {
        if self.s.speed_offer_seen && self.offer.visible_until.is_none() {
            return;
        }
        let now = ctx.input(|i| i.time);
        if self.starter_install.is_some()
            || self.browse.is_some()
            || self.s.page != Page::Create
            || self.variations.is_some()
            || !self.s.welcome_seen
            || self.welcome.open
            || self.transfer.is_some()
            || self.scans != 0
            || self.live.busy()
            || self.benchmark.is_open()
            || !ctx.input(|i| i.focused)
            || !self.speed_test_ready()
            || self.offer.visible_until.is_some_and(|until| now >= until)
        {
            self.offer.visible_until = None;
            return;
        }
        if !self.inputs_ready(now) {
            return;
        }
        if self.offer.visible_until.is_none() {
            self.offer.visible_until = Some(now + 15.);
            self.s.speed_offer_seen = true;
            self.mark_changed();
        }
        let mut dismiss = false;
        let color = accent(self.s.view.theme);
        let area = Area::new(Id::new("speed-offer"))
            .order(Order::Foreground)
            .movable(false)
            .anchor(Align2::RIGHT_BOTTOM, vec2(-20., -56.))
            .fade_in(!self.s.view.reduced)
            .show(ctx, |ui| {
                card().fill(PANEL).inner_margin(12).show(ui, |ui| {
                    ui.set_width(246.);
                    ui.horizontal(|ui| {
                        let (icon, _) = ui.allocate_exact_size(Vec2::splat(20.), Sense::hover());
                        Icon::Cpu.paint(ui.painter(), icon.center(), 18., color);
                        dismiss |= self.speed_test_link(ui);
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            dismiss |= Icon::Close
                                .button(ui, "Dismiss · available in Setup → Hardware")
                                .clicked();
                        });
                    });
                    hint(ui, "Compare CPU settings for this model.");
                });
            });
        if dismiss {
            self.offer.visible_until = None;
            ctx.request_repaint();
        } else {
            if area.response.contains_pointer() {
                self.offer.visible_until = Some(now + 15.);
            }
            ctx.request_repaint_after(Duration::from_secs_f64(
                self.offer.visible_until.unwrap() - now,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_offer_waits_for_real_files_then_expires_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, dir.path().into(), Instant::now())?;
        app.benchmark.test_parallelism(4);
        app.s.welcome_seen = true;
        app.s.page = Page::Create;
        app.s.workers.renderer = app.root.join("engine");
        app.s.gen_settings.model = app.root.join("missing");
        fs::write(&app.s.workers.renderer, b"never run")?;
        let frame = |app: &mut Studio, time: f64| {
            let _ = ctx.run(
                RawInput {
                    time: Some(time),
                    focused: true,
                    ..Default::default()
                },
                |ctx| app.speed_offer(ctx),
            );
        };
        frame(&mut app, 0.);
        super::super::tests::spin(&mut app, |a| a.offer.ready.is_some())?;
        frame(&mut app, 0.1);
        assert!(!app.s.speed_offer_seen && app.offer.ready == Some(false));
        app.s.gen_settings.model = app.root.join("model");
        fs::write(&app.s.gen_settings.model, b"fixture")?;
        app.welcome.open = true;
        frame(&mut app, 1.);
        assert!(!app.s.speed_offer_seen);
        app.welcome.open = false;
        frame(&mut app, 2.);
        super::super::tests::spin(&mut app, |a| a.offer.ready == Some(true))?;
        frame(&mut app, 3.);
        assert!(app.s.speed_offer_seen && app.offer.visible_until.is_some());
        assert!(!app.benchmark.busy() && !app.benchmark.is_open());
        frame(&mut app, 20.);
        frame(&mut app, 21.);
        assert!(app.offer.visible_until.is_none());
        app.save_state();
        drop(app);
        let mut reopened = Studio::new(&ctx, dir.path().into(), Instant::now())?;
        frame(&mut reopened, 22.);
        assert!(reopened.s.speed_offer_seen && reopened.offer.paths.is_empty());
        Ok(())
    }
}
