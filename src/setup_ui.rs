//! Independent, initially closed settings groups. Closing a section never cancels a job.
use crate::icons::{Icon, external_link};
use crate::{
    app::{Page, Pick, Studio},
    sky::*,
    ui::*,
};
use bop_not_slop::{
    bootstrap, generation,
    runtime::{Status, Task, stamp},
    tagger, training, updates, vision,
};
use eframe::egui::{collapsing_header::CollapsingState, *};
use std::path::Path;

const RELEASE: &str = "https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/tree/downloads/v0.4.0";
const TRAINER: &str =
    "https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/tree/downloads/v0.4.0/trainer-licenses";

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Item {
    Generation,
    Training,
    Base,
    Hardware,
    Folders,
    Starter,
    Face,
    Hand,
    Portrait,
    Person,
    Captions,
    Downloads,
    Updates,
    Workspace,
    Accounts,
    Appearance,
    Motion,
}
use Item::*;

const GROUPS: [(&str, &[Item]); 3] = [
    ("Engines", &[Generation, Training, Base, Hardware]),
    (
        "Models",
        &[
            Folders, Starter, Face, Hand, Portrait, Person, Captions, Downloads,
        ],
    ),
    (
        "Preferences",
        &[Updates, Workspace, Accounts, Appearance, Motion],
    ),
];

impl Item {
    fn heading(self) -> (Icon, &'static str, &'static str) {
        match self {
            Generation => (
                Icon::Wand,
                "Generation",
                "Vulkan works across GPU brands. CUDA requires compatible NVIDIA drivers. CPU uses system memory. Only select a trusted local executable.",
            ),
            Training => (
                Icon::Train,
                "Training",
                "Choose a trainer for your hardware. Only select a trusted executable. It runs with your local permissions.",
            ),
            Base => (
                Icon::Stack,
                "SD 1.5 training files",
                "Optional offline training base including the CLIP tokenizer. Review both sources before downloading.",
            ),
            Hardware => (
                Icon::Cpu,
                "Hardware",
                "Device information collected at startup. Available memory can change.",
            ),
            Folders => (
                Icon::FolderAdd,
                "Model folders",
                "Add existing checkpoints and LoRAs to your library. Files stay in place.",
            ),
            Starter => (
                Icon::Image,
                "Starter model",
                "SDXS makes quick 512 × 512 drafts. Use one step and guidance 1. Review the model card before downloading.",
            ),
            Face => (
                Icon::Face,
                "Face detection",
                "Find faces in Create. The latest detector download becomes active.",
            ),
            Portrait => (
                Icon::Face,
                "Portrait detection",
                "A larger face detector for Create. It takes more time per image.",
            ),
            Person => (
                Icon::Image,
                "Person segmentation",
                "Follow the outline of each person. Includes Microsoft ONNX Runtime for local detection.",
            ),
            Hand => (
                Icon::Hand,
                "Hand detection",
                "Find hands in Create. The latest detector download becomes active.",
            ),
            Captions => (
                Icon::Captions,
                "Captioning",
                "Choose optional WD14 tags or detailed SmolVLM captions. Review model terms before downloading.",
            ),
            Downloads => (
                Icon::Download,
                "Downloads",
                "View progress, cancel or retry downloads in Queue.",
            ),
            Updates => (
                Icon::Refresh,
                "Updates",
                "Check GitHub for new releases. You choose when to install them.",
            ),
            Workspace => (
                Icon::Drives,
                "Workspace",
                "Prompts, training images and history stay on this device. Online searches and downloads use the network.",
            ),
            Accounts => (
                Icon::Key,
                "Accounts",
                "Use a separate optional API key for each provider. Keys are kept in memory until you exit.",
            ),
            Appearance => (
                Icon::Swatch,
                "Appearance",
                "Choose the accent color throughout BNO.",
            ),
            Motion => (
                Icon::Galaxy,
                "Motion",
                "Drag the galaxy to rotate. Use the arrow keys to select a model and / to search.",
            ),
        }
    }
    fn matches(self, task: &Task) -> bool {
        match task {
            Task::Renderer(_) | Task::AutoRenderer => self == Generation,
            Task::Trainer(_) | Task::AutoTrainer => self == Training,
            Task::TrainingBase => self == Base,
            Task::Tagger | Task::Vision => self == Captions,
            Task::Weight(name) => self.weight().is_some_and(|prefix| name.starts_with(prefix)),
            Task::Download(_) => self == Downloads,
            _ => false,
        }
    }
    fn weight(self) -> Option<&'static str> {
        match self {
            Starter => Some("SDXS"),
            Face => Some("Face"),
            Hand => Some("Hand"),
            Portrait => Some("Portrait"),
            Person => Some("Person"),
            _ => None,
        }
    }
}

fn help(response: Response, text: &str) {
    let display = |ui: &mut Ui| {
        ui.set_max_width(288.);
        ui.add(Label::new(text).wrap());
    };
    if response.has_focus() && !response.hovered() {
        response.show_tooltip_ui(display);
    } else {
        response.on_hover_ui(display);
    }
}

fn details(ui: &mut Ui, label: &str, text: &str, value: Option<&Path>) {
    let r = Icon::Info.quiet(ui, label);
    let popup = Popup::from_toggle_button_response(&r).width(268.);
    if !popup.is_open() && !r.clicked() {
        help(r, text);
    }
    popup.show(|ui| {
        ui.set_max_width(268.);
        ui.add(Label::new(text).wrap());
        if let Some(path) = value
            && Icon::Copy.action(ui, "Copy path").clicked()
        {
            ui.ctx().copy_text(path.display().to_string());
            ui.close();
        }
    });
}

fn link(ui: &mut Ui, name: &str, url: &str) {
    external_link(ui, name, url);
}

impl Studio {
    pub(crate) fn engine_options(&mut self, trainer: bool) {
        self.open_setup_section(if trainer { Training } else { Generation });
    }

    pub(crate) fn starter_options(&mut self) {
        self.open_setup_section(Starter);
    }

    fn open_setup_section(&mut self, item: Item) {
        self.ctx
            .data_mut(|d| d.insert_temp(Id::new("setup-target"), item));
        let id = Id::new(("bno-setup-section", item));
        let mut state = CollapsingState::load_with_default_open(&self.ctx, id, false);
        state.set_open(true);
        state.store(&self.ctx);
        self.s.page = Page::Setup;
    }

    pub fn settings(&mut self, ctx: &Context) {
        CentralPanel::default()
            .frame(Frame::new().inner_margin(Margin::symmetric(22, 18)))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("setup-scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        let width = ui.available_width();
                        let pad = ((width - 1540.) * 0.5).clamp(0., 127.).floor();
                        Frame::new()
                            .inner_margin(Margin::symmetric(pad as i8, 0))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.spacing_mut().item_spacing.x = 16.;
                                if width >= 940. {
                                    ui.columns(3, |columns| {
                                        for (i, col) in columns.iter_mut().enumerate() {
                                            self.setup_column(col, i);
                                        }
                                    });
                                } else {
                                    for i in 0..GROUPS.len() {
                                        self.setup_column(ui, i);
                                        ui.add_space(12.);
                                    }
                                }
                            });
                    });
            });
    }

    fn setup_column(&mut self, ui: &mut Ui, index: usize) {
        let (label, items) = GROUPS[index];
        let c = accent(self.s.view.theme);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.;
            ui.label(
                RichText::new(format!("0{}  /", index + 1))
                    .font(strong(11.))
                    .color(c),
            );
            ui.label(RichText::new(label).font(strong(19.)));
            let y = ui.min_rect().center().y;
            ui.painter().hline(
                ui.cursor().left()..=ui.max_rect().right(),
                y,
                Stroke::new(1., LINE),
            );
        });
        if index == 0
            && Icon::FolderAdd
                .full(ui, "Reopen welcome")
                .on_hover_text("Choose model folders, browse Discover or check your image engine.")
                .clicked()
        {
            self.open_welcome();
        }
        for &item in items {
            ui.push_id(item, |ui| self.setup_item(ui, item, c));
        }
    }

    fn setup_item(&mut self, ui: &mut Ui, item: Item, c: Color32) {
        let (symbol, label, tip) = item.heading();
        let id = Id::new(("bno-setup-section", item));
        let mut state = CollapsingState::load_with_default_open(ui.ctx(), id, false);
        let reduced = self.s.view.reduced;
        let active = self.active.as_ref().filter(|a| {
            self.s
                .jobs
                .iter()
                .rev()
                .find(|j| j.id == a.id)
                .is_some_and(|j| item.matches(&j.task))
        });
        let last = self.s.jobs.iter().rev().find(|j| item.matches(&j.task));
        let pending =
            last.is_some_and(|job| matches!(job.status, Status::Running | Status::Waiting));
        let failed = last.is_some_and(|j| j.status == Status::Failed);
        let mut frame = card().inner_margin(0).corner_radius(13).begin(ui);
        let body = &mut frame.content_ui;
        body.set_min_width(body.available_width());
        body.spacing_mut().item_spacing.y = 0.;
        let (rect, r) = body.allocate_exact_size(vec2(body.available_width(), 56.), Sense::click());
        let target = Id::new("setup-target");
        if body.ctx().data(|d| d.get_temp::<Item>(target)) == Some(item) {
            body.ctx().data_mut(|d| d.remove::<Item>(target));
            r.scroll_to_me(Some(Align::TOP));
        }
        let r = r.on_hover_cursor(CursorIcon::PointingHand);
        if r.clicked() {
            state.toggle(body);
        }
        let open = state.is_open();
        let highlighted = open || r.has_focus() || r.hovered();
        frame.frame.stroke.color = if r.has_focus() {
            c
        } else if highlighted {
            c.gamma_multiply(0.65)
        } else {
            LINE
        };
        r.widget_info(|| {
            let description = match active.map(|a| a.progress) {
                Some((_, 0)) => format!("{label}, preparing"),
                Some((done, total)) => format!(
                    "{label}, {:.0}% complete",
                    100. * (done as f64 / total as f64).min(1.)
                ),
                None if failed => format!("{label}, download failed"),
                None if pending => format!("{label}, waiting"),
                None => label.to_owned(),
            };
            WidgetInfo::selected(WidgetType::CollapsingHeader, true, open, description)
        });
        let t = if reduced {
            f32::from(open)
        } else {
            state.openness(body.ctx())
        };
        let p = body.painter();
        let x = rect.left_center() + vec2(27., 0.);
        p.rect_filled(
            Rect::from_center_size(x, Vec2::splat(32.)),
            10,
            c.gamma_multiply(if highlighted { 0.18 } else { 0.085 }),
        );
        symbol.paint(p, x, 20., c);
        p.text(
            x + vec2(28., 0.),
            Align2::LEFT_CENTER,
            label,
            strong(15.),
            if highlighted { c } else { TEXT },
        );
        let y = rect.right_center() - vec2(22., 0.);
        let rot = emath::Rot2::from_angle(std::f32::consts::FRAC_PI_2 * t);
        let a = rot * vec2(-2., -4.);
        let b = rot * vec2(2., 0.);
        let d = rot * vec2(-2., 4.);
        p.add(Shape::line(
            vec![y + a, y + b, y + d],
            Stroke::new(1.6, if highlighted { c } else { MUTED }),
        ));
        let indicator = y - vec2(23., 0.);
        if let Some(job) = active {
            let (done, total) = job.progress;
            if total > 0 {
                let fraction = (done as f32 / total as f32).clamp(0., 1.);
                p.line_segment(
                    [
                        rect.left_bottom() + vec2(13., -1.),
                        rect.left_bottom() + vec2(13. + (rect.width() - 26.) * fraction, -1.),
                    ],
                    Stroke::new(2., c),
                );
                p.text(
                    indicator,
                    Align2::RIGHT_CENTER,
                    format!("{:.0}%", fraction * 100.),
                    FontId::proportional(12.),
                    c,
                );
            } else {
                Icon::Busy.paint(p, indicator - vec2(8., 0.), 16., c);
            }
        } else if failed {
            Icon::Warning.paint(p, indicator - vec2(8., 0.), 17., Color32::LIGHT_RED);
        } else if item == Updates && self.s.updates.available().is_some() {
            p.circle_filled(indicator, 4., c);
        }
        let suffix = if failed {
            "\nLast job failed. Open Queue to review it."
        } else {
            ""
        };
        help(r, &format!("{tip}{suffix}"));
        let mut contents = |ui: &mut Ui| {
            Frame::new()
                .inner_margin(Margin {
                    left: 16,
                    right: 16,
                    top: 0,
                    bottom: 14,
                })
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.style_mut().wrap_mode = Some(TextWrapMode::Wrap);
                    ui.spacing_mut().item_spacing = vec2(7., 7.);
                    if (pending || failed) && item != Downloads && full(ui, "Open queue").clicked()
                    {
                        self.s.page = Page::Queue;
                    }
                    self.setup_options(ui, item, pending);
                    details(ui, "Details", tip, None);
                });
        };
        if reduced {
            state.store(body.ctx());
            if open {
                contents(body);
            }
        } else {
            state.show_body_unindented(body, contents);
        }
        frame.end(ui);
    }

    fn setup_options(&mut self, ui: &mut Ui, item: Item, pending: bool) {
        let c = accent(self.s.view.theme);
        match item {
            Generation => {
                if !self.installing(false)
                    && !self.installing(true)
                    && !bootstrap::plan(&self.s.workers).is_empty()
                    && full(ui, "Set up missing components").clicked()
                {
                    for task in bootstrap::plan(&self.s.workers) {
                        self.enqueue(task);
                    }
                }
                let path = &self.s.workers.renderer;
                if !path.as_os_str().is_empty() {
                    details(
                        ui,
                        &format!(
                            "{}  ·  {}",
                            self.file_state(crate::app::Slot::Renderer),
                            short(&filename(path), 22)
                        ),
                        &format!("{}\n{}", generation::RELEASE, path.display()),
                        Some(path),
                    );
                }
                if !self.installing(false) {
                    for e in generation::engines() {
                        let title = e.name.split('·').next().unwrap_or(&e.name).trim();
                        let response = Icon::Download
                            .full(ui, &format!("Install {title}    ·    {}", bytes(e.bytes)));
                        if response.clicked() {
                            self.enqueue(Task::Renderer(e.name));
                        } else {
                            help(response, &e.name);
                        }
                    }
                }
                if full(ui, "Locate image engine").clicked() {
                    self.pick(Pick::Renderer);
                }
                link(
                    ui,
                    "Source & license",
                    "https://github.com/leejet/stable-diffusion.cpp",
                );
            }
            Training => {
                let path = &self.s.workers.trainer;
                if !path.as_os_str().is_empty() {
                    details(
                        ui,
                        &format!(
                            "{}  ·  {}",
                            self.file_state(crate::app::Slot::Trainer),
                            short(&filename(path), 22)
                        ),
                        &path.display().to_string(),
                        Some(path),
                    );
                }
                if !self.installing(true) {
                    for (name, cuda) in [
                        (training::CUDA_ENGINE_INFO, true),
                        (training::ENGINE_INFO, false),
                    ] {
                        if !name.is_empty() && full(ui, &format!("Install  ·  {name}")).clicked() {
                            self.enqueue(Task::Trainer(cuda));
                        }
                    }
                }
                if full(ui, "Locate Plakat").clicked() {
                    self.pick(Pick::Trainer);
                }
                link(ui, "Source & license", TRAINER);
            }
            Hardware => {
                ui.add(Label::new(self.hardware.as_str()).wrap());
                self.speed_test_link(ui);
                row(ui, "sd-cli", generation::RELEASE);
                row(ui, "Plakat", training::VERSION);
            }
            Base => {
                link(
                    ui,
                    "SD 1.5 model & terms",
                    "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
                );
                link(
                    ui,
                    "CLIP tokenizer",
                    "https://huggingface.co/openai/clip-vit-large-patch14",
                );
                if !pending && full(ui, "Prepare training files  ·  2.14 GB").clicked() {
                    self.enqueue(Task::TrainingBase);
                }
            }
            Folders => {
                if primary(ui, "Index an existing folder", c).clicked() {
                    self.pick(Pick::Folder);
                }
            }
            Starter | Face | Hand | Portrait | Person => {
                if item == Person && !tagger::SUPPORTED {
                    hint(ui, "Requires Windows x64 or Linux glibc x64");
                }
                if item == Person && tagger::SUPPORTED {
                    link(
                        ui,
                        "ONNX Runtime · MIT",
                        "https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0",
                    );
                }
                if let Some(w) = generation::starter_weights().into_iter().find(|w| {
                    item.weight()
                        .is_some_and(|prefix| w.name.starts_with(prefix))
                }) {
                    ui.label(w.name.as_str());
                    link(ui, &format!("{}  ·  Model card", w.license), &w.source);
                    if !pending && full(ui, &format!("Download  ·  {}", bytes(w.bytes))).clicked()
                    {
                        self.enqueue(Task::Weight(w.name));
                    }
                }
            }
            Captions => {
                link(
                    ui,
                    "WD14  ·  Model card",
                    "https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2",
                );
                if !tagger::SUPPORTED {
                    hint(ui, "Unavailable on this platform");
                } else if tagger::installed(&self.root) {
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(17.), Sense::hover());
                        Icon::Approved.paint(ui.painter(), r.center(), 17., c);
                        ui.colored_label(c, "Installed");
                    });
                } else if !pending
                    && full(ui, &format!("Download  ·  {} MB", tagger::DOWNLOAD_MB)).clicked()
                {
                    self.enqueue(Task::Tagger);
                }
                if tagger::SUPPORTED {
                    rule(ui);
                    link(ui, "SmolVLM  ·  Apache 2.0", vision::MODEL_CARD);
                    link(ui, "llama.cpp  ·  MIT", vision::ENGINE_PAGE);
                    if vision::installed(&self.root) {
                        ui.colored_label(c, "Installed");
                    } else if !pending
                        && full(ui, &format!("Download  ·  {} MB", vision::DOWNLOAD_MB)).clicked()
                    {
                        self.enqueue(Task::Vision);
                    }
                }
            }
            Downloads => {
                if full(ui, "Open queue").clicked() {
                    self.s.page = Page::Queue;
                }
            }
            Updates => {
                details(
                    ui,
                    &format!("Bop not Slop  {}", updates::CURRENT),
                    &self.s.updates.status(stamp()),
                    None,
                );
                switch(
                    ui,
                    "Check for updates daily",
                    &mut self.s.updates.automatic,
                    c,
                    self.s.view.reduced,
                );
                self.update_button(ui);
                if self.checking_updates {
                    hint(ui, "Checking GitHub…");
                } else if full(ui, "Check now").clicked() {
                    self.check_updates();
                }
                link(ui, "Release notes & downloads", updates::PAGE);
                link(ui, "Published notices", RELEASE);
            }
            Workspace => {
                details(
                    ui,
                    "Data folder",
                    &format!(
                        "{}\nFirst UI pass  ·  {:.0} ms",
                        self.root.display(),
                        self.elapsed
                    ),
                    Some(&self.root),
                );
                if let Ok(n) = fs2::available_space(&self.root) {
                    row(ui, "Free space", &bytes(n));
                }
                if full(ui, "Show data folder").clicked() {
                    self.open(self.root.clone());
                }
            }
            Accounts => {
                for (index, label) in ["Civitai", "Civitai.red"].iter().enumerate() {
                    let name = ui.label(*label);
                    let response = ui
                        .add(
                            TextEdit::singleline(&mut self.tokens[index])
                                .password(true)
                                .hint_text("API key")
                                .desired_width(f32::INFINITY),
                        )
                        .labelled_by(name.id);
                    help(response, "Session only. Keys are cleared when you exit.");
                }
            }
            Appearance => {
                ui.horizontal_wrapped(|ui| {
                    for (index, name) in ["Ice", "Ember", "Iris"].iter().enumerate() {
                        if pill(ui, name, index == self.s.view.theme, THEMES[index]).clicked() {
                            self.s.view.theme = index;
                        }
                    }
                });
            }
            Motion => {
                let view = &mut self.s.view;
                let reduced = view.reduced;
                switch(ui, "Reduced motion", &mut view.reduced, c, reduced);
                switch(ui, "Rotate galaxy", &mut view.animate, c, view.reduced);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sections_start_closed_and_toggle_independently() -> anyhow::Result<()> {
        let ctx = Context::default();
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&ctx, dir.path().to_owned(), std::time::Instant::now())?;
        let draw = |app: &mut Studio| {
            let _ = ctx.run(RawInput::default(), |ctx| app.settings(ctx));
        };
        let section =
            |item| CollapsingState::load(&ctx, Id::new(("bno-setup-section", item))).unwrap();
        draw(&mut app);
        for (_, items) in GROUPS {
            for &item in items {
                assert!(!section(item).is_open());
            }
        }
        let mut first = section(Generation);
        first.set_open(true);
        first.store(&ctx);
        draw(&mut app);
        assert!(section(Generation).is_open());
        assert!(!section(Training).is_open());
        let before = app.s.jobs.len();
        app.starter_options();
        draw(&mut app);
        assert!(section(Starter).is_open());
        assert!(!section(Training).is_open());
        assert_eq!(app.s.jobs.len(), before);
        Ok(())
    }
    #[test]
    fn distinct_sections_for_downloads_and_engine_setup() {
        let mut ids = std::collections::HashSet::new();
        for (_, group) in GROUPS {
            for item in group {
                assert!(ids.insert(*item));
            }
        }
        let mut tasks = vec![
            Task::AutoRenderer,
            Task::AutoTrainer,
            Task::TrainingBase,
            Task::Trainer(true),
            Task::Tagger,
            Task::Vision,
        ];
        tasks.extend(
            generation::starter_weights()
                .into_iter()
                .map(|w| Task::Weight(w.name)),
        );
        for task in tasks {
            assert_eq!(ids.iter().filter(|item| item.matches(&task)).count(), 1);
        }
    }
}
