//! Train uses exact tag boundaries plus a separate, case-insensitive substring search.
use super::*;

#[derive(Default, PartialEq, Clone)]
pub(super) struct Filter {
    include: String,
    exclude: String,
    text: String,
    any: bool,
    picked: bool,
    tagged: bool,
    required: Vec<String>,
    forbidden: Vec<String>,
    needle: String,
}
fn normalize(s: &str) -> String {
    s.trim()
        .trim_start_matches('#')
        .replace('_', " ")
        .to_lowercase()
}

impl Filter {
    fn compile(&mut self) {
        let parse = |s: &str| {
            s.split(',')
                .map(normalize)
                .filter(|s| !s.is_empty())
                .take(32)
                .collect::<Vec<_>>()
        };
        self.required = parse(&self.include);
        self.forbidden = parse(&self.exclude);
        self.needle = self.text.trim().to_lowercase();
    }
    pub(super) fn active(&self) -> bool {
        self.tagged
            || self.picked
            || !self.required.is_empty()
            || !self.forbidden.is_empty()
            || !self.needle.is_empty()
    }
    fn matches(&self, text: &str, picked: bool, scores: Option<&Scores>, threshold: f32) -> bool {
        if self.picked && !picked
            || !self.needle.is_empty() && !text.to_lowercase().contains(&self.needle)
        {
            return false;
        }
        let scores = || {
            scores
                .into_iter()
                .flatten()
                .filter(|(_, score)| *score >= threshold)
        };
        if self.tagged && scores().next().is_none() {
            return false;
        }
        if self.required.is_empty() && self.forbidden.is_empty() {
            return true;
        }
        let tags = text
            .split([',', '\n'])
            .chain(scores().map(|(t, _)| t.as_str()))
            .map(normalize)
            .collect::<Vec<_>>();
        let has = |word: &String| tags.contains(word);
        !self.forbidden.iter().any(has)
            && (self.required.is_empty()
                || if self.any {
                    self.required.iter().any(has)
                } else {
                    self.required.iter().all(has)
                })
    }
}
impl CaptionStudio {
    pub(super) fn visible(&self, s: &Sample, t: &Training) -> bool {
        let text = existing(s, t);
        (!self.missing || text.is_empty())
            && self.filter.matches(
                text,
                self.selected.contains(&s.path),
                self.results.get(&s.path),
                self.cutoff(),
            )
    }
    pub(super) fn filter_menu(&mut self, ui: &mut Ui) {
        let f = &mut self.filter;
        ui.menu_button(if f.active(){"Filters •"}else{"Filters"},|ui|{
            ui.set_width(264.);
            let old=f.clone();
            ui.add(TextEdit::singleline(&mut f.text).hint_text("Search captions").char_limit(256).desired_width(f32::INFINITY));
            ui.add(TextEdit::singleline(&mut f.include).hint_text("Include tags, comma separated").char_limit(512).desired_width(f32::INFINITY)).on_hover_text("Use exact WD14 tags or comma-separated words from your captions. Up to 32 tags.");
            ui.add(TextEdit::singleline(&mut f.exclude).hint_text("Exclude tags, comma separated").char_limit(512).desired_width(f32::INFINITY));
            ui.horizontal(|ui|{
                ui.selectable_value(&mut f.any,false,"All");
                ui.selectable_value(&mut f.any,true,"Any");
            });
            ui.checkbox(&mut f.tagged,"Detected tags").on_hover_text("Images with a WD14 tag above the current threshold.");
            ui.checkbox(&mut f.picked,"Selected only");
            if ui.button("Clear filters").clicked(){*f=Filter::default(); self.missing=false;}
            if *f!=old {f.compile(); self.anchor=None;}
        }).response.on_hover_text("Search captions and detected tags. Suggestions and bulk edits only affect visible images.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn literal_tags_and_exclusions_handle_underscores_and_caption_substrings() {
        let mut f = Filter {
            include: "#blue_hair, night".into(),
            exclude: "rain".into(),
            text: "rainBOW".into(),
            ..Default::default()
        };
        f.compile();
        let cap = "night, rainbow";
        let scores = vec![("blue hair".into(), 0.8)];
        assert!(f.matches(cap, false, Some(&scores), 0.5));
        assert!(!f.matches(cap, false, Some(&scores), 0.9));
        f.any = true;
        assert!(f.matches(cap, false, None, 0.8));
        assert!(!f.matches("night, rainbow, rain", false, None, 0.8));
        f.picked = true;
        f.tagged = true;
        assert!(!f.matches(cap, true, None, 0.5));
        assert!(!f.matches(cap, false, Some(&scores), 0.5));
        assert!(f.matches(cap, true, Some(&scores), 0.5));
    }
}
