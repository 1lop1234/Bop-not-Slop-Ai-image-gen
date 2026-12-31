//! Persist the public feed order separately from files in the user's library.
//! Source ranks are independent. Interleaving avoids comparing unlike metrics.
use super::*;
use anyhow::Result;
use bop_not_slop::runtime::stamp;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

const REFRESH_MS: u64 = 6 * 60 * 60 * 1000;

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct Discovery {
    pub grid: bool,
    pub previews: bool,
    pub automatic: bool,
    pub enabled: [bool; 4],
    pub library: HashSet<String>,
    popular: [Vec<String>; 4],
    checked: [u64; 4],
}
impl Default for Discovery {
    fn default() -> Self {
        Self {
            grid: true,
            previews: true,
            automatic: true,
            enabled: [true; 4],
            library: Default::default(),
            popular: Default::default(),
            checked: [0; 4],
        }
    }
}
#[derive(Default, Clone, Copy, PartialEq)]
pub(super) enum Order {
    #[default]
    Popular,
    Recent,
    Downloads,
    Likes,
    Cached,
}
#[derive(Default)]
pub struct Browser {
    pub(super) source: Option<usize>,
    pub(super) order: Order,
    pub(super) errors: [Option<String>; 4],
    pub(super) loading: [bool; 4],
    pub(super) scroll_top: bool,
    started: bool,
    pub(super) refine: filters::Filters,
    pub(super) tags: Option<(usize, bool, Vec<String>)>,
    pub(super) filter: Option<(String, String, Kind, catalog::Refinements)>,
    results: [Option<Vec<String>>; 4],
}
impl Studio {
    pub fn clear_filters(&mut self) {
        self.query.clear();
        self.kind = Kind::Other;
        self.family = "All".into();
        self.browser.source = None;
        self.browser.refine = Default::default();
        self.browser.order = Order::Popular;
        self.browser.scroll_top = true;
        self.saved = false;
        self.right = false;
    }

    pub fn start_discovery(&mut self) {
        if self.browser.started || !self.s.discovery.automatic || self.pending != 0 {
            return;
        }
        self.browser.started = true;
        self.fetch_feed(true);
    }

    pub(super) fn fetch_feed(&mut self, automatic: bool) {
        // Never send partially typed text during an automatic refresh.
        let (q, f, k) = if automatic {
            (String::new(), "All".to_owned(), Kind::Other)
        } else {
            (self.query.trim().to_owned(), self.family.clone(), self.kind)
        };
        let terms = if automatic {
            catalog::Refinements::default()
        } else {
            self.browser.refine.remote()
        };
        let basic = terms == catalog::Refinements::default();
        let baseline = q.is_empty() && f == "All" && k == Kind::Other && basic;
        self.serial = self.serial.wrapping_add(1);
        self.pending = 0;
        self.browser.started = true;
        self.browser.loading = [false; 4];
        self.browser.results = Default::default();
        self.browser.filter = (!baseline).then(|| (q.clone(), f.clone(), k, terms.clone()));
        if !automatic {
            self.browser.scroll_top = true;
            if self.browser.order == Order::Cached {
                self.browser.order = Order::Popular;
            }
            self.retry_thumbnails();
        }
        let now = stamp();
        for (slot, src) in SOURCES.into_iter().enumerate() {
            let prefs = &self.s.discovery;
            if !prefs.enabled[slot]
                || (!automatic && self.browser.source.is_some_and(|s| s != slot))
            {
                continue;
            }
            if automatic
                && now
                    .checked_sub(prefs.checked[slot])
                    .is_some_and(|age| age < REFRESH_MS)
                && !prefs.popular[slot].is_empty()
                && !self.models.is_empty()
            {
                continue;
            }
            let token = self.source_token(src);
            let (query, family, serial) = (q.clone(), f.clone(), self.serial);
            self.pending += 1;
            self.browser.loading[slot] = true;
            self.browser.errors[slot] = None;
            let terms = terms.clone();
            self.spawn(move || {
                let result = if !basic {
                    terms.request(src, &query, &family, k, token.as_deref())
                } else if query.is_empty() {
                    catalog::popular(src, &family, k, token.as_deref())
                } else {
                    catalog::search(src, &query, &family, k, token.as_deref())
                };
                Ok(Msg::Hits(serial, slot, result))
            });
        }
    }

    pub fn receive_catalog(&mut self, serial: usize, slot: usize, result: Result<Vec<Model>>) {
        if serial != self.serial || slot >= 4 || !self.browser.loading[slot] {
            return;
        }
        self.browser.loading[slot] = false;
        self.pending = self.pending.saturating_sub(1);
        if !self.s.discovery.enabled[slot] {
            return;
        }
        match result {
            Ok(items) => {
                let ids = items.iter().map(|m| m.id().to_owned()).collect();
                if self.browser.filter.is_some() {
                    self.browser.results[slot] = Some(ids);
                } else {
                    self.s.discovery.popular[slot] = ids;
                    self.s.discovery.checked[slot] = stamp();
                    self.mark_changed();
                }
                self.browser.tags = None;
                self.merge(items);
            }
            Err(e) => self.browser.errors[slot] = Some(format!("{e:#}")),
        }
    }

    fn selected_provider(&self, model: &Model) -> Option<&'static str> {
        if self.s.page != Page::Discover {
            return self.browser.source.map(|i| SOURCES[i]);
        }
        self.browser.source.map(|i| SOURCES[i]).or_else(|| {
            let n = SOURCES.iter().position(|&s| s == model.source)?;
            if self.s.discovery.enabled[n] {
                return None;
            }
            SOURCES.iter().enumerate().find_map(|(i, &s)| {
                (self.s.discovery.enabled[i] && model.alternates.iter().any(|alt| alt.source == s))
                    .then_some(s)
            })
        })
    }
    pub(super) fn view_model(&self, model: &Model) -> Model {
        self.selected_provider(model)
            .map_or_else(|| model.clone(), |source| model.for_source(source))
    }

    pub(super) fn visible(&self) -> Vec<usize> {
        let remote = self.s.page == Page::Discover;
        let q = self.query.trim().to_lowercase();
        let browser = &self.browser;
        let prefs = &self.s.discovery;
        let refine = &browser.refine;
        let base = if refine.compatible {
            self.current_checkpoint()
        } else {
            None
        };
        let creator = refine
            .creator
            .trim()
            .trim_start_matches('@')
            .trim()
            .to_lowercase();
        let matches_search = browser.filter.as_ref().is_some_and(|(query, f, k, terms)| {
            query == self.query.trim()
                && *f == self.family
                && *k == self.kind
                && *terms == refine.remote()
        });
        let active = |i: usize| prefs.enabled[i] && browser.source.is_none_or(|s| s == i);
        let mut rank = HashMap::new();
        let primary = remote && !self.saved && browser.order != Order::Cached;
        if primary {
            for i in 0..4 {
                if !active(i) {
                    continue;
                }
                let ids = if matches_search {
                    browser.results[i].as_ref()
                } else if !refine.active()
                    && q.is_empty()
                    && self.family == "All"
                    && self.kind == Kind::Other
                {
                    Some(&prefs.popular[i])
                } else {
                    None
                };
                if let Some(ids) = ids {
                    for (n, id) in ids.iter().enumerate() {
                        let weight = n * 4 + i;
                        let old = rank.entry(id.as_str()).or_insert(weight);
                        *old = (*old).min(weight);
                    }
                }
            }
        }
        let mut indices = Vec::new();
        for (i, m) in self.models.iter().enumerate() {
            if self.saved && !self.s.favorites.contains(m.id()) {
                continue;
            }
            if !remote {
                if m.path.is_none()
                    && !prefs.library.contains(m.id())
                    && !self.s.favorites.contains(m.id())
                {
                    continue;
                }
                if refine.local && m.source != "Local" {
                    continue;
                }
                if let Some(i) = browser.source
                    && m.source != SOURCES[i]
                    && !m.alternates.iter().any(|a| a.source == SOURCES[i])
                {
                    continue;
                }
            } else {
                if !SOURCES.iter().enumerate().any(|(i, &name)| {
                    active(i) && (m.source == name || m.alternates.iter().any(|o| o.source == name))
                }) && (m.path.is_none()
                    || browser.source.is_some()
                    || primary && !rank.is_empty())
                {
                    continue;
                }
                if primary && !rank.is_empty() && !rank.contains_key(m.id()) {
                    continue;
                }
                if primary
                    && matches_search
                    && rank.is_empty()
                    && browser
                        .results
                        .iter()
                        .enumerate()
                        .any(|(i, r)| active(i) && r.is_some())
                {
                    continue;
                }
            }
            // Read source-specific fields only when an active predicate needs them.
            let filtered;
            let m = if (refine.active()
                || self.kind != Kind::Other
                || self.family != "All"
                || !q.is_empty())
                && !m.alternates.is_empty()
                && let Some(src) = self.selected_provider(m)
                && src != m.source
            {
                filtered = m.for_source(src);
                &filtered
            } else {
                m
            };
            if (self.kind != Kind::Other && m.kind != self.kind)
                || (self.family != "All" && m.family != self.family)
            {
                continue;
            }
            let saved = || prefs.library.contains(m.id()) || self.s.favorites.contains(m.id());
            if refine.active()
                && !refine.matches(
                    m,
                    base,
                    refine.availability == filters::Availability::Saved && saved(),
                    &creator,
                )
            {
                continue;
            }
            if primary && matches_search && rank.contains_key(m.id()) || m.matches(&q) {
                indices.push(i);
            }
        }
        let alternate = |i: usize| {
            let m = &self.models[i];
            let src = self.selected_provider(m)?;
            m.alternates.iter().find(|a| a.source == src)
        };
        let date = |i: usize| alternate(i).map_or(&self.models[i].published, |m| &m.published);
        if !self.s.discovery.grid && !self.s.view.list && self.s.view.layout == 2 {
            indices.sort_by_key(|&i| date(i));
        } else {
            use std::cmp::Reverse;
            match browser.order {
                Order::Popular if !rank.is_empty() => indices
                    .sort_by_key(|&i| rank.get(self.models[i].id()).copied().unwrap_or(usize::MAX)),
                Order::Recent => indices.sort_by_key(|&i| Reverse(date(i))),
                Order::Downloads => indices.sort_by_key(|&i| {
                    Reverse(alternate(i).map_or(self.models[i].downloads, |m| m.downloads))
                }),
                Order::Likes => indices.sort_by_key(|&i| {
                    Reverse(alternate(i).map_or(self.models[i].likes, |m| m.likes))
                }),
                _ => {}
            }
        }
        // Both Tensor providers can feature the same version. Keep both
        // independent records for exact provider filters and file permissions.
        if primary && browser.source.is_none() {
            let mut seen = HashSet::new();
            indices.retain(|&i| {
                let model = &self.models[i];
                if matches!(model.source.as_str(), "Tensor.Art" | "TensorHub")
                    && let Some((_, id)) = model.url.rsplit_once('/')
                    && !id.is_empty()
                {
                    return seen.insert((id, model.name.as_str(), model.version.as_str()));
                }
                true
            });
        }
        indices
    }
}
