//! Offline library, adapter discovery, and verified installation. All IO is blocking:
//! run on a worker thread. Only filtering and identity comparisons belong in a frame.
use std::{collections::HashMap, path::PathBuf, sync::OnceLock};

use serde::{Deserialize, Serialize};

mod local;
mod network;
mod tensor;
mod transfer;

pub use local::tensor_header;
pub(crate) use local::{is_anima, modified_ms};
pub use local::{scan, scan_report};
pub use network::{
    Refinements, monthly, popular, popular_versions, preview, search, search_url, valid_model_url,
    valid_preview_url,
};
pub use transfer::{attach_file, install};

pub const SOURCES: [&str; 4] = ["Civitai", "Civitai.red", "Tensor.Art", "TensorHub"];

pub const FAMILIES: &[&str] = &[
    "All",
    "SDXL 1.0",
    "Pony",
    "Illustrious",
    "SD 1.5",
    "SD 2.1",
    "Flux.1 D",
    "Flux.1 S",
    "SD 3.5",
    "ZImageTurbo",
    "Qwen",
    "Anima",
    "Krea 2",
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Lora,
    Checkpoint,
    #[default]
    Other,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Origin {
    pub tags: Vec<String>,
    pub triggers: Vec<String>,
    pub name: String,
    pub family: String,
    pub kind: Kind,
    pub published: String,
    pub preview: String,
    pub download: String,
    pub bytes: u64,
    pub downloads: u64,
    pub likes: u64,
    pub source: String,
    pub creator: String,
    pub url: String,
    pub version: String,
    pub license: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Model {
    pub name: String,
    pub creator: String,
    pub version: String,
    pub family: String,
    pub source: String,
    pub url: String,
    pub license: String,
    pub sha256: String,
    pub published: String,
    pub preview: String,
    pub tags: Vec<String>,
    pub triggers: Vec<String>,
    pub bytes: u64,
    pub downloads: u64,
    pub likes: u64,
    pub path: Option<PathBuf>,
    pub modified_ms: Option<u64>,
    pub kind: Kind,
    pub alternates: Vec<Origin>,
    pub download: String,
    #[serde(skip)]
    index: OnceLock<String>,
    // A per-tab view may have a different source from the canonical listing.
    #[serde(skip)]
    canonical_id: Option<String>,
}

impl Model {
    pub fn installable(&self) -> bool {
        self.path.is_none() && network::download_url(self).is_ok()
    }

    /// Civitai uses a digest. Tensor listings keep their immutable version URL
    /// after matching a file so bookmarks and selections remain valid.
    /// Local files without digests retain their full path.
    pub fn id(&self) -> &str {
        if let Some(id) = &self.canonical_id {
            return id;
        }
        if tensor::supports(&self.source) && !self.url.is_empty() {
            return &self.url;
        }
        if !self.sha256.is_empty() {
            return &self.sha256;
        }
        self.path
            .as_deref()
            .and_then(|p| p.to_str())
            .unwrap_or(&self.url)
    }

    /// Pass an already lowercased query once per search. The normalized index is
    /// created lazily and never duplicates the persisted catalog.
    pub fn matches(&self, lower_query: &str) -> bool {
        let lower_query = lower_query.trim();
        if lower_query.is_empty() {
            return true;
        }
        if let Some(creator) = lower_query.strip_prefix('@') {
            let name = creator.trim();
            return self.creator.to_lowercase().contains(name)
                || self
                    .alternates
                    .iter()
                    .any(|o| o.creator.to_lowercase().contains(name));
        }
        if let Some(tag) = lower_query.strip_prefix('#') {
            return self
                .tags
                .iter()
                .any(|t| t.to_lowercase().contains(tag.trim()));
        }
        let haystack = self.index.get_or_init(|| {
            let mut words = format!(
                "{} {} {} {} {} ",
                self.name, self.creator, self.family, self.source, self.version
            );
            for tag in self.tags.iter().chain(&self.triggers) {
                words.push_str(tag);
                words.push(' ');
            }
            for origin in &self.alternates {
                words.push_str(&origin.source);
                words.push(' ');
                words.push_str(&origin.creator);
                words.push(' ');
            }
            words.to_lowercase()
        });
        lower_query
            .split_whitespace()
            .all(|word| haystack.contains(word))
    }

    /// None means the architecture is unknown or the weights may load but were
    /// tuned for another variant of the base model.
    pub fn compatible(&self, other: &Self) -> Option<bool> {
        let a = architecture(&self.family)?;
        let b = architecture(&other.family)?;
        if a != b {
            return Some(false);
        }
        let standard_xl = |name: &str| matches!(name, "SDXL" | "SDXL 1.0");
        (self.family == other.family || standard_xl(&self.family) && standard_xl(&other.family))
            .then_some(true)
    }

    /// Select this platform's own creator terms, preview and download.
    /// Older cached alternates that lack delivery metadata remain link-only
    /// until the provider is refreshed. No source can borrow another's token.
    pub fn for_source(&self, source: &str) -> Self {
        let mut view = self.clone();
        if self.source == source {
            return view;
        }
        let Some(i) = view.alternates.iter().position(|o| o.source == source) else {
            return view;
        };
        let origin = std::mem::replace(&mut view.alternates[i], self.origin());
        view.index.take();
        view.canonical_id = Some(self.id().to_owned());
        view.source = origin.source;
        view.creator = origin.creator;
        view.tags = origin.tags;
        view.triggers = origin.triggers;
        view.version = origin.version;
        view.url = origin.url;
        view.license = origin.license;
        view.download = origin.download;
        view.preview = origin.preview;
        view.likes = origin.likes;
        view.downloads = origin.downloads;
        view.published = origin.published;
        if !origin.name.is_empty() {
            view.name = origin.name;
        }
        if !origin.family.is_empty() {
            view.family = origin.family;
        }
        if view.path.is_none() {
            view.bytes = origin.bytes;
            if origin.kind != Kind::Other {
                view.kind = origin.kind;
            }
        }
        if !valid_model_url(source, &view.url) || network::download_url(&view).is_err() {
            view.download.clear();
        }
        if !valid_preview_url(source, &view.preview) {
            view.preview.clear();
        }
        view
    }

    fn origin(&self) -> Origin {
        Origin {
            tags: self.tags.clone(),
            triggers: self.triggers.clone(),
            name: self.name.clone(),
            family: self.family.clone(),
            kind: self.kind,
            published: self.published.clone(),
            preview: self.preview.clone(),
            download: self.download.clone(),
            bytes: self.bytes,
            downloads: self.downloads,
            likes: self.likes,
            source: self.source.clone(),
            creator: self.creator.clone(),
            url: self.url.clone(),
            version: self.version.clone(),
            license: self.license.clone(),
        }
    }

    fn upsert_origin(&mut self, origin: Origin, fresh: bool) {
        if origin.url == self.url || origin.url.is_empty() {
            return;
        }
        if let Some(existing) = self.alternates.iter_mut().find(|o| o.url == origin.url) {
            if fresh && *existing != origin {
                *existing = origin;
                self.index.take();
            }
        } else {
            self.alternates.push(origin);
            self.index.take();
        }
    }

    fn combine(&mut self, mut other: Self) {
        if self.path.is_some()
            && self.url == other.url
            && self.source == other.source
            && self.kind == other.kind
            && other.path.is_none()
        {
            // Refresh listing information independently of verified file details.
            self.likes = other.likes;
            self.downloads = other.downloads;
            self.preview.clone_from(&other.preview);
            self.license.clone_from(&other.license);
            self.download.clone_from(&other.download);
            self.tags.clone_from(&other.tags);
            self.triggers.clone_from(&other.triggers);
            self.creator.clone_from(&other.creator);
            self.index.take();
        }
        // A re-scan must never erase the verified attribution for a local install.
        let refresh = (self.path.is_none() || other.path.is_some())
            && self.url == other.url
            && self.source == other.source;
        let relink = self.source == "Local"
            && other.source == "Local"
            && self.path == other.path
            && (self.bytes != other.bytes || self.modified_ms != other.modified_ms);
        let install = self.path.is_none() && other.path.is_some() && other.source != "Local";
        let swapped =
            refresh || relink || install || (self.source == "Local" && other.source != "Local");
        if swapped {
            std::mem::swap(self, &mut other);
        }
        if self.path.is_none() {
            self.path = other.path.take();
            self.modified_ms = other.modified_ms;
        }
        if other.source != "Local" && !other.url.is_empty() {
            other.alternates.push(other.origin());
        }
        for origin in other.alternates {
            self.upsert_origin(origin, !swapped);
        }
    }
}

fn architecture(family: &str) -> Option<&str> {
    match family {
        "SDXL 1.0" | "SDXL" | "Pony" | "Illustrious" | "NoobAI" => Some("xl"),
        "SD 1.4" | "SD 1.5" => Some("sd1"),
        "Flux.1 D" | "Flux.1 S" => Some("flux1"),
        "ZImageBase" | "ZImageTurbo" => Some("zimage"),
        "SD 2.1" | "SD 3.5" | "Qwen" | "Anima" | "Krea 2" => Some(family),
        _ => None,
    }
}

/// Expected file hashes join provider records while filesystem paths prevent
/// duplicate rows on re-scan. Local display names are never deduplication keys.
pub fn merge(items: &mut Vec<Model>, incoming: Vec<Model>) {
    // An explicit match can join an existing local file, a saved listing
    // and a previous install. Keep the provider's stable ID and attribution.
    let mut incoming = incoming;
    for linked in incoming.iter_mut().filter(|m| {
        SOURCES.contains(&m.source.as_str()) && m.path.is_some() && !m.sha256.is_empty()
    }) {
        items.retain(|old| {
            if old.id() == linked.id() {
                return true;
            }
            if (tensor::supports(&linked.source) && old.sha256 == linked.sha256)
                || (old.source == "Local" && old.path == linked.path)
            {
                if old.source != "Local" && !old.url.is_empty() {
                    linked.upsert_origin(old.origin(), true);
                }
                for origin in &old.alternates {
                    linked.upsert_origin(origin.clone(), true);
                }
                return false;
            }
            true
        });
    }
    let mut ids = HashMap::with_capacity(items.len() + incoming.len());
    let mut paths = HashMap::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        ids.insert(item.id().to_owned(), idx);
        if !item.sha256.is_empty() && tensor::supports(&item.source) {
            ids.insert(item.sha256.clone(), idx);
            for origin in &item.alternates {
                if tensor::supports(&origin.source) && valid_model_url(&origin.source, &origin.url)
                {
                    ids.insert(origin.url.clone(), idx);
                }
            }
        }
        if let Some(path) = &item.path {
            paths.insert(path.clone(), idx);
        }
    }
    for item in incoming {
        if let Some(&idx) = ids.get(item.id()) {
            if let Some(p) = &item.path {
                paths.insert(p.clone(), idx);
            }
            items[idx].combine(item);
        } else if let Some(&idx) = item.path.as_ref().and_then(|p| paths.get(p)) {
            // A file replaced outside the studio must not inherit the previous
            // file's trusted digest. Retain the catalog record for a re-download.
            let changed =
                items[idx].bytes != item.bytes || items[idx].modified_ms != item.modified_ms;
            if changed && items[idx].source != "Local" {
                let path = items[idx].path.take().expect("path indexed above");
                items[idx].modified_ms = None;
                if tensor::supports(&items[idx].source) {
                    ids.remove(&items[idx].sha256);
                    items[idx].sha256.clear();
                    items[idx].bytes = 0;
                    // Alternate origins were joined solely by the verified file.
                    for origin in items[idx].alternates.drain(..) {
                        ids.remove(&origin.url);
                    }
                    items[idx].index.take();
                }
                ids.insert(item.id().to_owned(), items.len());
                paths.insert(path, items.len());
                items.push(item);
            } else if changed || !item.sha256.is_empty() {
                // Reimporting a local path can add a digest after deduplication.
                ids.remove(items[idx].id());
                ids.insert(item.id().to_owned(), idx);
                items[idx] = item;
            }
        } else {
            let idx = items.len();
            ids.insert(item.id().to_owned(), idx);
            if let Some(p) = &item.path {
                paths.insert(p.clone(), idx);
            }
            items.push(item);
        }
    }
}

#[cfg(test)]
mod tests;
