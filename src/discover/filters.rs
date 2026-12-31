//! Transient filters shared by the local library and provider browser.
use super::*;
use std::collections::HashMap;

#[derive(Default, Clone, Copy, PartialEq)]
pub(super) enum Availability {
    #[default]
    Any,
    Installed,
    Downloadable,
    Saved,
}

impl Availability {
    fn label(self) -> &'static str {
        match self {
            Self::Any => "Any availability",
            Self::Installed => "Installed",
            Self::Downloadable => "Downloadable",
            Self::Saved => "Saved",
        }
    }
}

#[derive(Default, Clone)]
pub(super) struct Filters {
    pub included: Vec<String>,
    pub excluded: Vec<String>,
    pub creator: String,
    pub any: bool,
    pub compatible: bool,
    pub availability: Availability,
    pub local: bool,
    tag_text: String,
    negate: bool,
}

pub(super) fn normalized(word: &str) -> String {
    word.trim().trim_start_matches('#').trim().to_lowercase()
}

impl Filters {
    pub fn active(&self) -> bool {
        self.compatible
            || self.availability != Availability::Any
            || !self.included.is_empty()
            || !self.excluded.is_empty()
            || !self.creator.trim().is_empty()
    }

    pub fn remote(&self) -> catalog::Refinements {
        catalog::Refinements {
            creator: self
                .creator
                .trim()
                .trim_start_matches('@')
                .trim()
                .to_owned(),
            tags: self.included.clone(),
            any: self.any && self.included.len() > 1,
        }
    }

    pub(super) fn include_tag(&mut self, word: &str, exclude: bool) {
        let key = normalized(word);
        let existing = if exclude {
            &self.excluded
        } else {
            &self.included
        };
        if !existing.contains(&key) {
            self.toggle(word, exclude);
        }
    }

    pub fn toggle(&mut self, word: &str, exclude: bool) {
        let key = normalized(word);
        if key.is_empty() || key.chars().count() > 128 || key.chars().any(char::is_control) {
            return;
        }
        let (target, opposite) = if exclude {
            (&mut self.excluded, &mut self.included)
        } else {
            (&mut self.included, &mut self.excluded)
        };
        opposite.retain(|t| *t != key);
        if let Some(idx) = target.iter().position(|t| *t == key) {
            target.remove(idx);
        } else {
            target.push(key);
        }
    }

    pub fn matches(&self, m: &Model, base: Option<&Model>, saved: bool, creator: &str) -> bool {
        if self.compatible
            && (m.kind != Kind::Lora || base.is_none_or(|b| m.compatible(b) != Some(true)))
        {
            return false;
        }
        if !creator.is_empty() && !m.creator.to_lowercase().contains(creator) {
            return false;
        }
        let has = |tag: &String| {
            m.tags.iter().any(|t| {
                let word = t.trim().trim_start_matches('#').trim();
                word.eq_ignore_ascii_case(tag) || (!word.is_ascii() && word.to_lowercase() == *tag)
            })
        };
        if self.excluded.iter().any(has)
            || (!self.included.is_empty()
                && if self.any {
                    !self.included.iter().any(has)
                } else {
                    !self.included.iter().all(has)
                })
        {
            return false;
        }
        match self.availability {
            Availability::Any => true,
            Availability::Installed => m.path.is_some(),
            Availability::Downloadable => m.installable(),
            Availability::Saved => saved,
        }
    }
}

fn tag_button(ui: &mut Ui, text: &str, active: bool, ink: Color32) -> Response {
    let color = if active { ink } else { TEXT };
    let label = RichText::new(short(text, 18)).size(12.).color(color);
    let button = Button::new(label)
        .corner_radius(11)
        .fill(if active {
            ink.gamma_multiply(0.13)
        } else {
            PANEL
        })
        .stroke(Stroke::new(
            1.,
            if active {
                ink.gamma_multiply(0.7)
            } else {
                LINE
            },
        ))
        .min_size(vec2(0., 24.));
    ui.add(button).on_hover_cursor(CursorIcon::PointingHand)
}

fn chips(
    ui: &mut Ui,
    state: &mut Filters,
    tags: impl Iterator<Item = String>,
    col: Color32,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4., 4.);
        for word in tags {
            let tag = normalized(&word);
            let exclude = state.excluded.contains(&tag);
            let selected = state.included.contains(&tag) || exclude;
            let ink = if exclude { Color32::LIGHT_RED } else { col };
            let action = if selected {
                "Remove"
            } else if state.negate {
                "Exclude"
            } else {
                "Include"
            };
            let resp = tag_button(ui, &word, selected, ink)
                .on_hover_text(format!("{action} #{word}\nRight-click to exclude."));
            if resp.clicked() || resp.secondary_clicked() {
                let negative =
                    resp.secondary_clicked() || if selected { exclude } else { state.negate };
                state.toggle(&word, negative);
                changed = true;
            }
        }
    });
    changed
}

impl Studio {
    pub(crate) fn current_checkpoint(&self) -> Option<&Model> {
        let path = &self.s.gen_settings.model;
        if path.as_os_str().is_empty() {
            return None;
        }
        self.models
            .iter()
            .find(|m| m.kind == Kind::Checkpoint && m.path.as_ref() == Some(path))
    }

    pub(crate) fn browse_loras(&mut self) {
        self.clear_filters();
        self.kind = Kind::Lora;
        self.s.page = Page::Library;
    }

    pub(super) fn refinements(&mut self, ui: &mut Ui, remote: bool, col: Color32) {
        let base = self
            .current_checkpoint()
            .filter(|m| m.compatible(m) == Some(true))
            .map(|m| format!("{} · {}", m.name, m.family));
        let before = self.browser.refine.remote();
        let f = &mut self.browser.refine;
        let mut changed = false;
        if self.kind != Kind::Checkpoint {
            let tooltip = base
                .as_ref()
                .map(|name| format!("LoRAs matching {name}. Hides unknown and related families."))
                .unwrap_or_else(|| {
                    "Choose a checkpoint with a known base family in Create.".into()
                });
            let compatible = ui
                .add_enabled(
                    base.is_some() || f.compatible,
                    Checkbox::new(&mut f.compatible, "Exact matches only"),
                )
                .on_hover_text(&tooltip)
                .on_disabled_hover_text(tooltip);
            changed |= compatible.changed();
        }
        ComboBox::from_id_salt("availability")
            .icon(crate::icons::combo_arrow)
            .selected_text(f.availability.label())
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for mode in [
                    Availability::Any,
                    Availability::Installed,
                    Availability::Downloadable,
                    Availability::Saved,
                ] {
                    let tip = match mode {
                        Availability::Any => "Show all matching models.",
                        Availability::Installed => "Weights indexed on this computer.",
                        Availability::Downloadable => "Eligible for a direct, verified install.",
                        Availability::Saved => "Favorite models and saved listings.",
                    };
                    changed |= ui
                        .selectable_value(&mut f.availability, mode, mode.label())
                        .on_hover_text(tip)
                        .changed();
                }
            });
        let creator = ui
            .add(
                TextEdit::singleline(&mut f.creator)
                    .char_limit(128)
                    .desired_width(f32::INFINITY)
                    .hint_text("@creator"),
            )
            .on_hover_text("Match a creator's name. Online searches use the provider username.");
        changed |= creator.changed();
        let mut submit = remote
            && creator.lost_focus()
            && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        section(ui, "Tags");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            for (label, value) in [("All", false), ("Any", true)] {
                if tag_button(ui, label, f.any == value, col)
                    .on_hover_text(if value {
                        "Match any included tag."
                    } else {
                        "Require every included tag."
                    })
                    .clicked()
                {
                    f.any = value;
                    changed = true;
                }
            }
            if tag_button(ui, "Exclude", f.negate, Color32::LIGHT_RED)
                .on_hover_text("Add new tags as exclusions. Existing filters stay in effect.")
                .clicked()
            {
                f.negate = !f.negate;
            }
        });
        ui.horizontal(|ui| {
            let input = ui.add(
                TextEdit::singleline(&mut f.tag_text)
                    .char_limit(128)
                    .desired_width((ui.available_width() - 43.).max(72.))
                    .hint_text(if f.negate { "Exclude tag" } else { "Add tag" }),
            );
            let enter =
                input.lost_focus() && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
            if enter || Icon::Add.button(ui, "Apply tag").clicked() {
                let text = std::mem::take(&mut f.tag_text);
                for tag in text.split(',') {
                    f.include_tag(tag, f.negate);
                }
                changed = true;
                submit |= enter && remote;
                input.request_focus();
            }
        });
        let count = self.models.len();
        if self
            .browser
            .tags
            .as_ref()
            .is_none_or(|(n, page, _)| *n != count || *page != remote)
        {
            let mut counts = HashMap::new();
            for m in self.models.iter().filter(|m| {
                remote
                    || m.path.is_some()
                    || self.s.discovery.library.contains(m.id())
                    || self.s.favorites.contains(m.id())
            }) {
                for word in &m.tags {
                    let word = normalized(word);
                    if !word.is_empty()
                        && word.chars().count() <= 128
                        && !word.chars().any(char::is_control)
                    {
                        *counts.entry(word).or_insert(0usize) += 1;
                    }
                }
            }
            let mut tags: Vec<_> = counts.into_iter().collect();
            tags.sort_unstable_by(|(a, x), (b, y)| y.cmp(x).then(a.cmp(b)));
            self.browser.tags = Some((
                count,
                remote,
                tags.into_iter().map(|(name, _)| name).collect(),
            ));
        }
        if let Some((_, _, all)) = &self.browser.tags {
            let partial = normalized(&f.tag_text);
            let list: Vec<_> = all
                .iter()
                .filter(|tag| {
                    tag.contains(&partial) && !f.included.contains(tag) && !f.excluded.contains(tag)
                })
                .take(6)
                .cloned()
                .collect();
            if !list.is_empty() && chips(ui, f, list.into_iter(), col) {
                f.tag_text.clear();
                changed = true;
            }
        }
        self.browser.scroll_top |= changed;
        if remote {
            if !self.local_search() {
                submit |= Icon::Search.full(ui, "Search online")
                    .on_hover_text("Search enabled catalogs with your current text, creator and tags. Exclusions stay local.").clicked();
            }
        } else if self.kind == Kind::Lora && Icon::Search.full(ui, "Discover LoRAs").clicked() {
            self.s.page = Page::Discover;
            self.browser.refine.local = false;
            self.browser.refine.availability = Availability::Any;
            self.browser.scroll_top = true;
            submit = true;
        }
        if submit {
            self.commit_search(true);
        } else if before != self.browser.refine.remote() {
            self.defer_search();
        }
    }

    pub(super) fn active_filters(&mut self, ui: &mut Ui, col: Color32) {
        let before = self.browser.refine.remote();
        let f = &mut self.browser.refine;
        if !f.active() {
            return;
        }
        let mut changed = false;
        ScrollArea::horizontal()
            .id_salt("active-filters")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if Icon::Close.button(ui, "Clear advanced filters").clicked() {
                        *f = Filters::default();
                        changed = true;
                    }
                    if f.compatible
                        && tag_button(ui, "Exact matches only", true, col)
                            .on_hover_text("Show all model families")
                            .clicked()
                    {
                        f.compatible = false;
                        changed = true;
                    }
                    if f.availability != Availability::Any
                        && tag_button(ui, f.availability.label(), true, col)
                            .on_hover_text("Show all availability")
                            .clicked()
                    {
                        f.availability = Availability::Any;
                        changed = true;
                    }
                    if !f.creator.trim().is_empty() {
                        let name = format!("@{}", f.creator.trim().trim_start_matches('@'));
                        if tag_button(ui, &name, true, col)
                            .on_hover_text(format!("Remove {name}"))
                            .clicked()
                        {
                            f.creator.clear();
                            changed = true;
                        }
                    }
                    if f.included.len() > 1 {
                        hint(ui, if f.any { "Any" } else { "All" });
                    }
                    for (negative, tags) in [(false, &mut f.included), (true, &mut f.excluded)] {
                        tags.retain(|word| {
                            let label = format!("{}#{word}", if negative { "− " } else { "" });
                            let keep = !tag_button(
                                ui,
                                &label,
                                true,
                                if negative { Color32::LIGHT_RED } else { col },
                            )
                            .on_hover_text(format!("Remove {label}"))
                            .clicked();
                            changed |= !keep;
                            keep
                        });
                    }
                });
            });
        self.browser.scroll_top |= changed;
        if changed && before != self.browser.refine.remote() {
            self.defer_search();
        }
    }

    pub(super) fn detail_tags(&mut self, ui: &mut Ui, m: &Model, col: Color32) {
        if m.tags.is_empty() {
            return;
        }
        section(ui, "Tags");
        let list = m
            .tags
            .iter()
            .filter(|s| {
                !s.is_empty() && s.chars().count() <= 128 && !s.chars().any(char::is_control)
            })
            .cloned();
        if chips(ui, &mut self.browser.refine, list, col) {
            self.defer_search();
        }
    }
}
