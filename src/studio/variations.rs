//! A captured recipe plus explicit edits. No prompt is sent to a provider.
use super::*;
use std::ops::Range;

const LIMIT: usize = 12;
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Words,
    Seeds,
    Strength,
}

pub(crate) struct Variations {
    original: Generation,
    regions: Vec<[f32; 4]>,
    parent: Option<u64>,
    mode: Mode,
    phrase: String,
    occurrence: usize,
    replacements: String,
    count: usize,
    adapter: usize,
    range: [f32; 2],
    locks: [bool; 6],
    error: String,
}

impl Variations {
    fn new(g: &Generation, parent: Option<u64>, selection: Option<Range<usize>>) -> Self {
        let mut phrase = String::new();
        let mut occurrence = 0;
        if let Some(range) =
            selection.filter(|r| !r.is_empty() && r.end <= g.prompt.chars().count())
        {
            let start = g.prompt.char_indices().nth(range.start).unwrap().0;
            phrase = g
                .prompt
                .chars()
                .skip(range.start)
                .take(range.len())
                .collect();

            // Overlapping words still refer to the exact highlighted occurrence.
            occurrence = occurrences(&g.prompt, &phrase)
                .position(|pos| pos == start)
                .unwrap_or(0);
        }
        Self {
            original: g.clone(),
            regions: vec![],
            parent,
            mode: Mode::Words,
            phrase,
            occurrence,
            replacements: String::new(),
            count: 3,
            adapter: 0,
            range: [0.4, 1.0],
            locks: [true; 6],
            error: String::new(),
        }
    }

    // Unlocked values follow the live controls. Locked ones stay at the value
    // they had when the window opened, even after another job finishes.
    fn recipe(&self, current: &Generation) -> Generation {
        let mut g = self.original.clone();
        let [seed, composition, model, stack, prompt, size] = self.locks;
        if !seed {
            g.seed = current.seed;
        }
        if !composition {
            g.steps = current.steps;
            g.cfg = current.cfg;
            g.strength = current.strength;
            g.sampler.clone_from(&current.sampler);
            g.scheduler.clone_from(&current.scheduler);
            g.init.clone_from(&current.init);
            g.mask.clone_from(&current.mask);
            g.effects.clone_from(&current.effects);
        }
        if !model {
            g.model.clone_from(&current.model);
            g.vae.clone_from(&current.vae);
            g.clip_l.clone_from(&current.clip_l);
            g.clip_g.clone_from(&current.clip_g);
            g.llm.clone_from(&current.llm);
            g.t5xxl.clone_from(&current.t5xxl);
            g.split_model = current.split_model;
            g.character.clone_from(&current.character);
        }
        if !stack {
            g.loras.clone_from(&current.loras);
        }
        if !prompt {
            g.prompt.clone_from(&current.prompt);
            g.negative.clone_from(&current.negative);
        }
        if !size {
            g.width = current.width;
            g.height = current.height;
        }
        g
    }

    fn plan(&self, base: &Generation) -> Result<Vec<Generation>, &'static str> {
        let mut result = Vec::new();
        match self.mode {
            Mode::Words => {
                if self.phrase.trim().is_empty() {
                    return Err("Select or type the part of the prompt to replace.");
                }
                let start = occurrences(&base.prompt, &self.phrase)
                    .nth(self.occurrence)
                    .ok_or("That text isn’t in the prompt. Check the wording and case.")?;
                for word in self
                    .replacements
                    .lines()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if result.len() == LIMIT {
                        return Err("Use up to 12 replacements per set.");
                    }
                    if word == self.phrase {
                        return Err("A replacement is identical to the original.");
                    }
                    let mut g = base.clone();
                    g.prompt
                        .replace_range(start..start + self.phrase.len(), word);
                    if result
                        .iter()
                        .any(|prev: &Generation| prev.prompt == g.prompt)
                    {
                        return Err("Remove duplicate replacements.");
                    }
                    result.push(g);
                }
                if result.is_empty() {
                    return Err("Type one replacement per line.");
                }
            }
            Mode::Seeds | Mode::Strength => {
                if !(2..=LIMIT).contains(&self.count) {
                    return Err("Choose between 2 and 12 images.");
                }
                for n in 0..self.count {
                    let mut g = base.clone();
                    if self.mode == Mode::Seeds {
                        g.seed = g.seed.wrapping_add(n as u32 + 1);
                    } else {
                        let [from, to] = self.range;
                        if (from - to).abs() < 0.001 {
                            return Err("Choose different starting and ending strengths.");
                        }
                        let l = g
                            .loras
                            .get_mut(self.adapter)
                            .ok_or("Add a LoRA to the stack first.")?;
                        l.weight = from + (to - from) * n as f32 / (self.count - 1) as f32;
                    }
                    result.push(g);
                }
            }
        }
        Ok(result)
    }
}

fn occurrences<'a>(text: &'a str, phrase: &'a str) -> impl Iterator<Item = usize> + 'a {
    text.char_indices()
        .filter_map(move |(i, _)| text[i..].starts_with(phrase).then_some(i))
}

fn estimate(jobs: &[Job], base: &Generation, count: usize) -> Option<u64> {
    let mut times: Vec<_> = jobs
        .iter()
        .rev()
        .filter_map(|j| {
            let Task::Generate(g, _) = &j.task else {
                return None;
            };
            (j.status == Status::Done
                && j.millis > 0
                && g.model == base.model
                && g.width == base.width
                && g.height == base.height
                && g.steps == base.steps
                && g.sampler == base.sampler
                && g.backend == base.backend
                && g.effects == base.effects
                && g.init.is_some() == base.init.is_some()
                && g.loras.len() == base.loras.len()
                && g.low_memory == base.low_memory
                && g.cache == base.cache)
                .then_some(j.millis)
        })
        .take(5)
        .collect();
    if times.len() < 2 {
        return None;
    }
    times.sort_unstable();
    Some(
        times[times.len() / 2]
            .saturating_mul(count as u64)
            .div_ceil(1000),
    )
}

impl Studio {
    pub(crate) fn start_variations(&mut self, selection: Option<Range<usize>>) {
        if self.variations.is_none() {
            let mut v = Variations::new(&self.s.gen_settings, self.s.parent, selection);
            v.regions = self.boxes.clone();
            self.variations = Some(v);
        }
    }
    pub(crate) fn queue_set(
        &mut self,
        mut ready: Vec<Generation>,
        parent: Option<u64>,
        regions: &[[f32; 4]],
    ) -> bool {
        if ready.is_empty() || ready.len() > LIMIT {
            self.error("Choose 1 to 12 images.");
            return false;
        }
        if ready.iter().any(|g| self.validate_render(g).is_none()) {
            return false;
        }
        // The set shares canvas dimensions, so create one immutable mask after all
        // candidates pass validation. Subsequent edits must not replace that mask.
        if !regions.is_empty() && ready[0].init.is_some() {
            if self.save_regions(&mut ready[0], regions).is_none() {
                return false;
            }
            let mask = ready[0].mask.clone();
            for g in ready.iter_mut().skip(1) {
                g.mask.clone_from(&mask);
            }
        }
        let count = ready.len();
        self.live.cancel();
        let mut group = None;
        for g in ready {
            let mut j = Job::new(Task::Generate(Box::new(g), parent), &self.s.jobs);
            j.variation_group = Some(*group.get_or_insert(j.id));
            self.s.jobs.push(j);
        }
        self.say(format!(
            "Queued {count} · Variations will appear together in History"
        ));
        self.save_state();
        self.ctx.request_repaint();
        true
    }

    pub(crate) fn variation_window(&mut self, ctx: &Context) {
        if self.s.page != Page::Create {
            return;
        }
        let Some(mut v) = self.variations.take() else {
            return;
        };
        let mut open = true;
        let mut queued = false;
        let col = accent(self.s.view.theme);
        Window::new("Variations")
            .id(Id::new("variations"))
            .open(&mut open)
            .collapsible(false)
            .fade_in(false)
            .default_pos(pos2(
                (ctx.screen_rect().width() - 410.) * 0.5,
                (ctx.screen_rect().height() - 650.).max(32.) * 0.5,
            ))
            .default_size(vec2(376., 550.))
            .max_height((ctx.screen_rect().height() - 115.).max(200.))
            .vscroll(true)
            .frame(card().fill(PANEL).inner_margin(16))
            .show(ctx, |ui| {
                queued = self.variation_body(ui, &mut v, col);
            });
        if open && !queued {
            self.variations = Some(v);
        }
    }
    fn variation_body(&mut self, ui: &mut Ui, v: &mut Variations, col: Color32) -> bool {
        let mut queued = false;
        ui.horizontal_wrapped(|ui| {
            for (mode, text) in [
                (Mode::Words, "Replace text"),
                (Mode::Seeds, "Seeds"),
                (Mode::Strength, "LoRA strength"),
            ] {
                if pill(ui, text, v.mode == mode, col).clicked() {
                    v.mode = mode;
                    v.error.clear();
                }
            }
        });
        let base = v.recipe(&self.s.gen_settings);
        if v.mode == Mode::Words {
            section(ui, "Replace");
            if ui
                .add(
                    TextEdit::singleline(&mut v.phrase)
                        .hint_text("Exact words in the prompt")
                        .desired_width(f32::INFINITY),
                )
                .changed()
            {
                v.occurrence = 0;
            }
            if !v.phrase.is_empty() {
                let n = occurrences(&base.prompt, &v.phrase).count();
                if n > 1 {
                    ui.horizontal(|ui| {
                        ui.label("Occurrence");
                        let mut pos = v.occurrence + 1;
                        ui.add(DragValue::new(&mut pos).range(1..=n));
                        v.occurrence = pos - 1;
                        hint(ui, format!("of {n}"));
                    });
                }
            }
            section(ui, "With");
            ui.add(
                TextEdit::multiline(&mut v.replacements)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("One replacement per line"),
            );
        } else {
            if v.mode == Mode::Strength {
                if !base.loras.is_empty() {
                    v.adapter = v.adapter.min(base.loras.len() - 1);
                    ComboBox::from_id_salt("vary-lora")
                        .selected_text(short(&filename(&base.loras[v.adapter].path), 32))
                        .show_ui(ui, |ui| {
                            for (i, l) in base.loras.iter().enumerate() {
                                ui.selectable_value(&mut v.adapter, i, filename(&l.path));
                            }
                        });
                }
                ui.horizontal(|ui| {
                    for (i, label) in ["From", "To"].iter().enumerate() {
                        ui.label(*label);
                        ui.add(
                            DragValue::new(&mut v.range[i])
                                .speed(0.01)
                                .range(-1.0..=2.0),
                        );
                    }
                });
            }
            ui.add(Slider::new(&mut v.count, 2..=LIMIT).text("Images"));
        }
        section(ui, "Keep locked");
        ui.horizontal_wrapped(|ui| {
            for (i, (name, help)) in [
                (
                    "Seed",
                    "The same starting noise can still produce different compositions.",
                ),
                (
                    "Composition",
                    "Steps, guidance, sampler, scheduler, source image and effects.",
                ),
                ("Model", "Base model and separate weights."),
                ("LoRAs", "Adapters and weights."),
                (
                    "Remaining prompt",
                    "Both prompts, apart from the selected phrase.",
                ),
                ("Resolution", "Width and height."),
            ]
            .iter()
            .enumerate()
            {
                if (i == 0 && v.mode == Mode::Seeds) || (i == 3 && v.mode == Mode::Strength) {
                    continue;
                }
                ui.checkbox(&mut v.locks[i], *name).on_hover_text(*help);
            }
        });
        hint(ui, "Unlocked settings follow edits in Create.");
        let base = v.recipe(&self.s.gen_settings);
        rule(ui);
        let model = if base.model.as_os_str().is_empty() {
            "No model selected".to_string()
        } else {
            short(&filename(&base.model), 22)
        };
        ui.add(
            Label::new(
                RichText::new(format!(
                    "{} · {} × {} · {} steps · {} LoRAs",
                    model,
                    base.width,
                    base.height,
                    base.steps,
                    base.loras.len()
                ))
                .color(MUTED)
                .size(12.),
            )
            .truncate(),
        )
        .on_hover_text(format!(
            "{}\nSeed {} · {} · {} · CFG {}\n{}",
            filename(&base.model),
            base.seed,
            base.sampler,
            base.scheduler,
            base.cfg,
            base.loras
                .iter()
                .map(|l| format!("{} · {:.2}", filename(&l.path), l.weight))
                .collect::<Vec<_>>()
                .join("\n")
        ));
        if let Some(base_model) = self
            .models
            .iter()
            .find(|m| m.path.as_ref() == Some(&base.model))
        {
            let warnings: Vec<_> = base
                .loras
                .iter()
                .filter(|l| l.weight != 0.)
                .filter_map(|l| {
                    self.models
                        .iter()
                        .find(|m| {
                            m.path.as_ref() == Some(&l.path)
                                && self.needs_lora_review(m, base_model)
                        })
                        .map(|_| l.path.clone())
                })
                .collect();
            if !warnings.is_empty() {
                ui.colored_label(
                    Color32::from_rgb(255, 196, 107),
                    "Different base · these LoRAs may fail or have no effect.",
                );
                if ui
                    .button("Try anyway")
                    .on_hover_text(
                        warnings
                            .iter()
                            .map(|p| filename(p))
                            .collect::<Vec<_>>()
                            .join("\n"),
                    )
                    .clicked()
                {
                    for path in warnings {
                        self.lora_trials.insert(path, base.model.clone());
                    }
                    v.error.clear();
                }
            }
        }
        match v.plan(&base) {
            Err(reason) => {
                if !(v.mode == Mode::Words
                    && !v.phrase.trim().is_empty()
                    && v.replacements.trim().is_empty())
                {
                    hint(ui, reason)
                }
            }
            Ok(set) => {
                ScrollArea::vertical()
                    .id_salt("before")
                    .max_height(105.)
                    .show(ui, |ui| {
                        for (i, g) in set.iter().enumerate() {
                            let text = match v.mode {
                                Mode::Words => g.prompt.clone(),
                                Mode::Seeds => format!("Seed {}", g.seed),
                                Mode::Strength => format!(
                                    "{} · {:.3}",
                                    filename(&g.loras[v.adapter].path),
                                    g.loras[v.adapter].weight
                                ),
                            };
                            ui.add(Label::new(format!("{}   {}", i + 1, text)).truncate())
                                .on_hover_text(format!(
                                    "{}\nSeed {} · {} · CFG {}\n{}",
                                    g.prompt,
                                    g.seed,
                                    g.sampler,
                                    g.cfg,
                                    filename(&g.model)
                                ));
                        }
                    });
                let eta = estimate(&self.s.jobs, &base, set.len())
                    .map_or(String::new(), |sec| format!("  ·  ~{sec} s"));
                if primary(ui,&format!("Generate {} {}{eta}",set.len(),if set.len()==1{"image"}else{"images"}),col)
                            .on_hover_text("Runs one at a time. Estimated from similar renders on this device when available.").clicked(){
                            let regions=if v.locks[1]{v.regions.clone()}else{self.boxes.clone()}; queued=self.queue_set(set,v.parent,&regions);
                            if !queued {v.error=self.note.clone();}
                        }
            }
        }
        if !v.error.is_empty() {
            ui.colored_label(
                if self.failed {
                    Color32::LIGHT_RED
                } else {
                    Color32::from_rgb(255, 196, 107)
                },
                &v.error,
            );
        }

        queued
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn recipe() -> Generation {
        Generation {
            prompt: "🌉 a cat / a cat".into(),
            negative: "cat".into(),
            seed: 9,
            model: "base.safetensors".into(),
            loras: vec![generation::Lora {
                path: "ink.safetensors".into(),
                weight: 0.8,
            }],
            ..Default::default()
        }
    }
    #[test]
    fn blank_until_typed_replaces_only_selected_occurrence_in_unicode_text() {
        let g = recipe();
        let mut v = Variations::new(&g, None, Some(12..15));
        assert_eq!(v.phrase, "cat");
        assert_eq!(v.occurrence, 1);
        assert_eq!(v.replacements, "");
        assert!(v.plan(&g).is_err());
        v.replacements = "moon\n\n森".into();
        let set = v.plan(&g).unwrap();
        assert_eq!(set.len(), 2);
        assert_eq!(set[0].prompt, "🌉 a cat / a moon");
        assert_eq!(set[1].prompt, "🌉 a cat / a 森");
        assert_eq!(set[0].negative, "cat");
        assert_eq!(set[0].seed, g.seed);
        assert_eq!(g, recipe());
        v.replacements = "cat".into();
        assert!(v.plan(&g).is_err());
        v.replacements = "moon\nmoon".into();
        assert!(v.plan(&g).is_err());
        v.replacements = (0..=LIMIT)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(v.plan(&g).is_err());
    }
    #[test]
    fn select_prompt_then_type_and_queue_in_create() -> anyhow::Result<()> {
        use eframe::egui::Event;
        let dir = tempfile::tempdir()?;
        let ctx = Context::default();
        let mut app = Studio::new(&ctx, dir.path().into(), std::time::Instant::now())?;
        app.s.page = Page::Create;
        app.s.workers.renderer = "test".into();
        app.s.gen_settings = recipe();
        app.s.gen_settings.prompt = "spring".into();
        app.s.gen_settings.loras.clear();
        let frame = |app: &mut Studio, events: Vec<Event>| {
            let out = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1360., 850.))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    app.create(ctx);
                    app.variation_window(ctx);
                },
            );
            out.shapes
                .into_iter()
                .filter_map(|s| match s.shape {
                    Shape::Text(t) => {
                        Some((t.galley.text().to_owned(), t.pos + t.galley.size() / 2.))
                    }
                    _ => None,
                })
                .collect::<std::collections::HashMap<_, _>>()
        };
        let click = |pos: Pos2| {
            let mut events = vec![Event::PointerMoved(pos)];
            for pressed in [true, false] {
                events.push(Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                });
            }
            events
        };
        frame(&mut app, vec![]);
        let labels = frame(&mut app, vec![]);
        frame(&mut app, click(labels["spring"]));
        frame(
            &mut app,
            vec![Event::Key {
                key: Key::A,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::COMMAND,
            }],
        );
        frame(&mut app, click(labels["Variations"]));
        let v = app.variations.as_ref().expect("opened from Create");
        assert_eq!(v.phrase, "spring");
        assert_eq!(v.replacements, "");
        frame(&mut app, vec![]);
        let labels = frame(&mut app, vec![]);
        frame(&mut app, click(labels["One replacement per line"]));
        frame(&mut app, vec![Event::Paste("winter\nautumn".into())]);
        let labels = frame(&mut app, vec![]);
        frame(&mut app, click(labels["Generate 2 images"]));
        assert_eq!(app.s.jobs.len(), 2, "{}", app.note);
        assert!(app.variations.is_none());
        assert_eq!(app.s.gen_settings.prompt, "spring");
        assert_eq!(app.s.jobs[0].variation_group, app.s.jobs[1].variation_group);
        for (j, expected) in app.s.jobs.iter().zip(["winter", "autumn"]) {
            let Task::Generate(g, _) = &j.task else {
                panic!()
            };
            assert_eq!(g.prompt, expected);
        }
        Ok(())
    }

    #[test]
    fn independent_locks_and_controlled_axes() {
        let g = recipe();
        let mut v = Variations::new(&g, None, None);
        let current = Generation {
            steps: 2,
            width: 512,
            height: 512,
            seed: 7,
            prompt: "new".into(),
            ..Default::default()
        };

        assert_eq!(v.recipe(&current), g);
        v.locks[0] = false;
        let changed = v.recipe(&current);
        assert_eq!(changed.seed, 7);
        assert_eq!(changed.prompt, g.prompt);
        assert_eq!(changed.steps, g.steps);
        assert_eq!(changed.loras, g.loras);
        v.locks = [false; 6];
        assert_eq!(v.recipe(&current), current);
        v.mode = Mode::Seeds;
        let set = v.plan(&g).unwrap();
        assert_eq!(
            set.iter().map(|g| g.seed).collect::<Vec<_>>(),
            vec![10, 11, 12]
        );
        v.mode = Mode::Strength;
        assert!(v.plan(&current).is_err());
        let set = v.plan(&g).unwrap();
        assert!((set[1].loras[0].weight - 0.7).abs() < 0.001);
        assert_eq!(set[1].prompt, g.prompt);
    }
    #[test]
    fn timing_requires_two_matching_successes() {
        let g = recipe();
        let mut j = Job::new(Task::Generate(Box::new(g.clone()), None), &[]);
        j.millis = 4200;
        j.status = Status::Done;
        assert_eq!(estimate(std::slice::from_ref(&j), &g, 3), None);
        assert_eq!(estimate(&[j.clone(), j.clone()], &g, 3), Some(13));
        let mut edited = g.clone();
        edited.steps += 2;
        assert_eq!(estimate(&[j.clone(), j], &edited, 3), None);
    }
}
