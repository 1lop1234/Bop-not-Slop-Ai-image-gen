//! Only committed Discover searches may contact providers. Keep the deadline
//! in the UI clock so keyboard input, paste and the last repaint share a timer.
use super::*;
use std::time::Duration;

const PAUSE_SECONDS: f64 = 1.0;

impl Studio {
    pub(super) fn local_search(&self) -> bool {
        self.s.page != Page::Discover
            || self.saved
            || self.browser.order == Order::Cached
            || matches!(
                self.browser.refine.availability,
                filters::Availability::Installed | filters::Availability::Saved
            )
            || !self
                .s
                .discovery
                .enabled
                .iter()
                .enumerate()
                .any(|(i, &enabled)| enabled && self.browser.source.is_none_or(|s| s == i))
    }

    pub(super) fn has_search_terms(&self) -> bool {
        let f = &self.browser.refine;
        let q = self.query.trim();
        !matches!(q, "" | "#" | "@" | "-#")
            || !f.included.is_empty()
            || !f.creator.trim().trim_start_matches('@').is_empty()
            || self.kind != Kind::Other
            || self.family != "All"
    }

    pub(super) fn defer_search(&mut self) {
        self.browser.scroll_top = true;
        self.browser.due = self
            .has_search_terms()
            .then(|| self.ctx.input(|i| i.time) + PAUSE_SECONDS);
        if self.browser.due.is_some() {
            self.ctx
                .request_repaint_after(Duration::from_secs_f64(PAUSE_SECONDS));
        }
    }

    pub(super) fn waiting_for_search(&self) -> bool {
        self.browser.due.is_some() && self.s.discovery.search_on_pause() && !self.local_search()
    }

    pub(super) fn poll_search(&mut self) {
        let Some(at) = self.browser.due else {
            return;
        };
        let now = self.ctx.input(|i| i.time);
        if at > now {
            self.ctx
                .request_repaint_after(Duration::from_secs_f64(at - now));
            return;
        }
        self.commit_search(false);
    }

    pub(super) fn current_listing(&self) -> bool {
        match &self.browser.filter {
            Some((query, family, kind, terms)) => {
                query == self.query.trim()
                    && *family == self.family
                    && *kind == self.kind
                    && *terms == self.browser.refine.remote()
            }
            None => !self.has_search_terms(),
        }
    }

    pub(super) fn fetching_matches(&self) -> bool {
        self.pending > 0
            && !self.local_search()
            && self.current_listing()
            && self.browser.loading.iter().enumerate().any(|(i, &busy)| {
                busy && self.s.discovery.enabled[i] && self.browser.source.is_none_or(|s| s == i)
            })
    }

    pub(super) fn commit_tokens(&mut self) {
        self.browser.due = None;
        if self.browser.refine.extract(&mut self.query) {
            // The search field has already painted this frame.
            self.ctx.request_repaint();
        }
        self.browser.scroll_top = true;
    }

    pub(super) fn commit_search(&mut self, explicit: bool) {
        self.commit_tokens();
        if self.local_search()
            || (!explicit && (!self.s.discovery.search_on_pause() || !self.has_search_terms()))
        {
            return;
        }
        if matches!(self.query.trim(), "#" | "-#" | "@") {
            return;
        }
        self.request_search();
    }
}

impl filters::Filters {
    /// Consume whole filter tokens only. Quoting supports multiword tags.
    /// Keep free text in the field and avoid toggling a repeated tag off.
    fn extract(&mut self, query: &mut String) -> bool {
        if !query.contains(['#', '@']) {
            return false;
        }
        let mut rest = query.trim();
        let mut text = Vec::new();
        let mut changed = false;
        while !rest.is_empty() {
            let token = ["-#", "#", "@"].into_iter().find(|p| rest.starts_with(p));
            if let Some(prefix) = token {
                let value = &rest[prefix.len()..];
                let parsed = if let Some(quoted) = value.strip_prefix('"') {
                    quoted.split_once('"').filter(|(_, after)| {
                        after.is_empty()
                            || after.starts_with(char::is_whitespace)
                            || after.starts_with(',')
                    })
                } else {
                    Some(
                        value.split_at(
                            value
                                .find(|c: char| c == ',' || c.is_whitespace())
                                .unwrap_or(value.len()),
                        ),
                    )
                };
                if let Some((word, tail)) = parsed {
                    let word = word.trim();
                    if !word.is_empty()
                        && !word.starts_with(['#', '@'])
                        && word.chars().count() <= 128
                        && !word.chars().any(char::is_control)
                    {
                        if prefix == "@" {
                            self.creator = word.to_owned();
                        } else {
                            self.include_tag(word, prefix == "-#");
                        }
                        changed = true;
                        rest = tail.trim_start_matches(',').trim_start();
                        continue;
                    }
                }
            }
            let (word, tail) = rest.split_at(rest.find(char::is_whitespace).unwrap_or(rest.len()));
            text.push(word);
            rest = tail.trim_start();
        }
        if changed {
            *query = text.join(" ");
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_filters_are_removed_without_toggling_duplicates() {
        let mut f = filters::Filters::default();
        let mut query = r#"red #Sky,#sky dragon -#mist @Ada #"line art" e@mail C#"#.to_owned();
        assert!(f.extract(&mut query));
        assert_eq!(query, "red dragon e@mail C#");
        assert_eq!(f.included, ["sky", "line art"]);
        assert_eq!(f.excluded, ["mist"]);
        assert_eq!(f.creator, "Ada");
        let mut q = "#mist #mist -#sky".to_owned();
        f.extract(&mut q);
        assert_eq!(q, "");
        assert_eq!(f.included, ["line art", "mist"]);
        assert_eq!(f.excluded, ["sky"]);
        assert_eq!(f.remote().tags, ["line art", "mist"]);
    }

    #[test]
    fn malformed_filters_stay_editable() {
        let mut f = filters::Filters::default();
        for invalid in [
            "#",
            "@",
            "-#",
            "abc#test",
            "name@example.com",
            "#\"unfinished",
            &format!("#{}", "a".repeat(129)),
        ] {
            let mut q = invalid.to_owned();
            assert!(!f.extract(&mut q));
            assert_eq!(q, invalid);
        }
        assert!(!f.active());
    }
}
