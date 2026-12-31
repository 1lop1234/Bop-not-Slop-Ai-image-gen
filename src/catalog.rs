//! Offline library, adapter discovery, and verified installation. All IO is blocking:
//! run on a worker thread. Only filtering and identity comparisons belong in a frame.
use std::{collections::HashMap, path::PathBuf, sync::OnceLock};

use serde::{Deserialize, Serialize};

mod local;
mod network;
mod transfer;

pub use local::scan;
pub use network::{preview, search, search_url};
pub use transfer::install;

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
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Lora,
    Checkpoint,
    #[default]
    Other,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Origin {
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
    pub path: Option<PathBuf>,
    pub modified_ms: Option<u64>,
    pub kind: Kind,
    pub alternates: Vec<Origin>,
    pub download: String,
    #[serde(skip)]
    index: OnceLock<String>,
}

impl Model {
    pub fn installable(&self) -> bool {
        self.path.is_none() && network::download_url(self).is_ok()
    }

    /// Catalog IDs use the provider's expected digest. Unhashed local files
    /// retain their full path until a duplicate is verified.
    pub fn id(&self) -> &str {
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
        (self.family == other.family).then_some(true)
    }

    fn origin(&self) -> Origin {
        Origin {
            source: self.source.clone(),
            creator: self.creator.clone(),
            url: self.url.clone(),
            version: self.version.clone(),
            license: self.license.clone(),
        }
    }

    fn combine(&mut self, mut other: Self) {
        // A re-scan must never erase the verified attribution for a local install.
        let refresh = self.path.is_none() && self.url == other.url && self.source == other.source;
        let relink = self.source == "Local"
            && other.source == "Local"
            && self.path == other.path
            && (self.bytes != other.bytes || self.modified_ms != other.modified_ms);
        if refresh || relink || (self.source == "Local" && other.source != "Local") {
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
            if origin.url != self.url && !self.alternates.contains(&origin) {
                self.alternates.push(origin);
                self.index.take();
            }
        }
    }
}

fn architecture(family: &str) -> Option<&str> {
    match family {
        "SDXL 1.0" | "SDXL" | "Pony" | "Illustrious" | "NoobAI" => Some("xl"),
        "SD 1.4" | "SD 1.5" => Some("sd1"),
        "Flux.1 D" | "Flux.1 S" => Some("flux1"),
        "ZImageBase" | "ZImageTurbo" => Some("zimage"),
        "SD 2.1" | "SD 3.5" | "Qwen" | "Anima" => Some(family),
        _ => None,
    }
}

/// Expected file hashes join provider records while filesystem paths prevent
/// duplicate rows on re-scan. Local display names are never deduplication keys.
pub fn merge(items: &mut Vec<Model>, incoming: Vec<Model>) {
    let mut ids = HashMap::with_capacity(items.len() + incoming.len());
    let mut paths = HashMap::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        ids.insert(item.id().to_owned(), idx);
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
