//! Bound concurrent image decodes and GPU texture retention independently.
use eframe::egui::TextureHandle;
use std::collections::HashMap;

const MAX_DECODES: usize = 3;
const MAX_ITEMS: usize = 160;
const MAX_BYTES: usize = 96 * 1024 * 1024;

struct Entry {
    used: u64,
    texture: Option<TextureHandle>,
}

#[derive(Default)]
pub(super) struct Previews {
    entries: HashMap<String, Entry>,
    pending: std::collections::HashSet<String>,
    in_flight: [usize; 2],
    clock: u64,
    generation: u64,
    bytes: usize,
}

pub(super) enum Lookup {
    Cached(Option<TextureHandle>),
    Load(u64),
}

impl Previews {
    #[cfg(test)]
    pub(super) fn busy(&self) -> bool {
        self.in_flight != [0; 2]
    }
    pub(super) fn retry(&mut self) {
        self.entries
            .retain(|key, e| !key.starts_with("remote/") || e.texture.is_some());
    }
    pub(super) fn clear(&mut self) -> u64 {
        self.entries.clear();
        self.pending.clear();
        self.bytes = 0;
        // Old decodes still count against the limit until they report back.
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    pub(super) fn current(&self, generation: u64) -> bool {
        generation == self.generation
    }

    pub(super) fn lookup(&mut self, key: &str) -> Lookup {
        self.clock += 1;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.used = self.clock;
            return Lookup::Cached(entry.texture.clone());
        }
        let lane = usize::from(key.starts_with("remote/"));
        if self.in_flight[lane] >= MAX_DECODES || !self.pending.insert(key.to_owned()) {
            return Lookup::Cached(None);
        }
        self.in_flight[lane] += 1;
        Lookup::Load(self.generation)
    }

    pub(super) fn complete(
        &mut self,
        generation: u64,
        key: String,
        load: impl FnOnce() -> Option<TextureHandle>,
    ) {
        self.in_flight[usize::from(key.starts_with("remote/"))] -= 1;
        if !self.current(generation) || !self.pending.remove(&key) {
            return;
        }
        let texture = load();
        self.clock += 1;
        self.bytes += texture.as_ref().map_or(0, TextureHandle::byte_size);
        self.entries.insert(
            key,
            Entry {
                used: self.clock,
                texture,
            },
        );
        while self.entries.len() > MAX_ITEMS || self.bytes > MAX_BYTES {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.used)
                .unwrap()
                .0
                .clone();
            let removed = self.entries.remove(&oldest).unwrap();
            self.bytes -= removed.texture.as_ref().map_or(0, TextureHandle::byte_size);
        }
    }
}

use anyhow::{Result, ensure};
use bop_not_slop::catalog::{self, Model};
use eframe::egui::ColorImage;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

// Store thumbnail pixels, never arbitrary provider responses. The URL and
// dimensions are part of the key. Reads have a strict allocation bound.
const DISK_BUDGET: u64 = 96 * 1024 * 1024;
const COVER_SIDE: usize = 480;
fn cached(path: &Path) -> Result<ColorImage> {
    use std::io::Read;
    let max = (COVER_SIDE * COVER_SIDE * 4 + 8) as u64;
    let meta = path.symlink_metadata()?;
    ensure!(
        meta.is_file() && (12..=max).contains(&meta.len()),
        "Invalid thumbnail"
    );
    let mut data = Vec::new();
    fs::File::open(path)?.take(max + 1).read_to_end(&mut data)?;
    ensure!(data.len() >= 12, "Short cover");
    let w = u32::from_le_bytes(data[..4].try_into()?) as usize;
    let h = u32::from_le_bytes(data[4..8].try_into()?) as usize;
    ensure!(
        (1..=COVER_SIDE).contains(&w)
            && (1..=COVER_SIDE).contains(&h)
            && data.len() == 8 + w * h * 4,
        "Wrong cover size"
    );
    Ok(ColorImage::from_rgba_premultiplied([w, h], &data[8..]))
}
fn save(cache: &Path, path: &Path, image: &ColorImage) -> Result<()> {
    fs::create_dir_all(cache)?;
    ensure!(cache.symlink_metadata()?.is_dir(), "Invalid cache");
    let mut data = Vec::with_capacity(8 + image.pixels.len() * 4);
    data.extend((image.width() as u32).to_le_bytes());
    data.extend((image.height() as u32).to_le_bytes());
    for color in &image.pixels {
        data.extend(color.to_array());
    }
    bop_not_slop::runtime::atomic_bytes(path, &data)?;
    let mut bytes = 0;
    let mut entries = vec![];
    for entry in fs::read_dir(cache)?.flatten() {
        let name = entry.file_name();
        let Some(stem) = name.to_str().and_then(|n| n.strip_suffix(".rgba")) else {
            continue;
        };
        if stem.len() != 64 || !stem.bytes().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        if let Ok(meta) = entry.path().symlink_metadata()
            && meta.is_file()
        {
            bytes += meta.len();
            entries.push((meta.modified().ok(), meta.len(), entry.path()));
        }
    }
    if bytes > DISK_BUDGET {
        entries.sort_unstable();
        for (_, n, old) in entries {
            if bytes <= DISK_BUDGET * 9 / 10 {
                break;
            }
            if old != path && fs::remove_file(old).is_ok() {
                bytes -= n;
            }
        }
    }
    Ok(())
}
pub(super) fn cover(model: &Model, cache: &Path, size: u32) -> Result<ColorImage> {
    ensure!(
        size as usize <= COVER_SIDE && catalog::valid_preview_url(&model.source, &model.preview),
        "Unavailable preview"
    );
    let digest = Sha256::new()
        .chain_update(model.preview.as_bytes())
        .chain_update(size.to_le_bytes())
        .finalize();
    let path = cache.join(format!("{digest:x}.rgba"));
    if let Ok(image) = cached(&path) {
        return Ok(image);
    }
    let image = super::decode(None, Some(model.clone()), size)?;
    let _ = save(cache, &path, &image);
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_preview_checks_dimensions_and_pixel_count() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("example.rgba");
        let img = ColorImage::filled([24, 32], eframe::egui::Color32::from_rgb(14, 22, 77));
        save(dir.path(), &path, &img)?;
        let read = cached(&path)?;
        assert_eq!(read.size, img.size);
        assert_eq!(read.pixels, img.pixels);
        fs::write(&path, [255; 12])?;
        assert!(cached(&path).is_err());
        Ok(())
    }

    #[test]
    fn stale_decodes_do_not_replace_newer_thumbnails_or_exceed_limit() {
        let mut c = Previews::default();
        let Lookup::Load(old) = c.lookup("a") else {
            panic!()
        };
        assert!(matches!(c.lookup("a"), Lookup::Cached(None)));
        let new = c.clear();
        assert!(matches!(c.lookup("a"), Lookup::Load(_)));
        assert!(matches!(c.lookup("b"), Lookup::Load(_)));
        assert!(matches!(c.lookup("c"), Lookup::Cached(None)));
        c.complete(old, "a".into(), || panic!("stale texture upload"));
        assert!(matches!(c.lookup("c"), Lookup::Load(_)));
        c.complete(new, "a".into(), || None);
        assert!(matches!(c.lookup("a"), Lookup::Cached(None)));
        assert_eq!(c.entries.len(), 1);
    }

    #[test]
    fn remote_covers_cannot_block_a_local_generation_preview() {
        let mut preview = Previews::default();
        for n in 0..MAX_DECODES {
            assert!(matches!(
                preview.lookup(&format!("remote/{n}")),
                Lookup::Load(_)
            ));
        }
        assert!(matches!(
            preview.lookup("remote/other"),
            Lookup::Cached(None)
        ));
        assert!(matches!(
            preview.lookup("local/render.png"),
            Lookup::Load(_)
        ));
    }
    #[test]
    fn scrolling_keeps_recent_items_and_evicts_the_oldest() {
        let mut c = Previews::default();
        for i in 0..=MAX_ITEMS {
            if i == MAX_ITEMS {
                let _ = c.lookup("0");
            }
            let key = i.to_string();
            let Lookup::Load(epoch) = c.lookup(&key) else {
                panic!()
            };
            c.complete(epoch, key, || None);
        }
        assert!(c.entries.contains_key("0"));
        assert!(!c.entries.contains_key("1"));
        assert_eq!(c.entries.len(), MAX_ITEMS);
    }
}
