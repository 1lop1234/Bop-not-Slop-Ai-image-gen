//! Background checks for the selected files. The UI never stats an unplugged
//! drive on a frame and a slow result for an old selection cannot unlock it.
use super::*;
use bop_not_slop::generation::anima::Layout;
use sha2::{Digest, Sha256};
use std::time::SystemTime;

// Only published BNO checkpoints with profile support belong here. File names,
// catalog metadata and model families are not proof of identity.
const RELEASES: &[(u64, &str)] = &[];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slot {
    Renderer,
    Trainer,
    Model,
    Training,
}
#[derive(Default, Clone, Copy)]
pub(crate) struct Checked {
    pub size: Option<u64>,
    pub free: Option<u64>,
    modified: Option<SystemTime>,
    reference: bool,
    layout: Option<Layout>,
    pub anima_missing: Option<[bool; 2]>,
}

fn check(
    path: &Path,
    root: &Path,
    slot: Slot,
    previous: Option<Checked>,
    releases: &[(u64, &str)],
) -> Checked {
    let Ok(meta) = path.metadata() else {
        return Checked::default();
    };
    if !meta.is_file() {
        return Checked::default();
    }
    let mut checked = Checked {
        size: Some(meta.len()),
        free: if slot == Slot::Training {
            fs2::available_space(root).ok()
        } else {
            None
        },
        modified: meta.modified().ok(),
        ..Checked::default()
    };
    if slot != Slot::Model {
        return checked;
    }
    if let Some(mut old) = previous
        && old.size == checked.size
        && old.modified.is_some()
        && old.modified == checked.modified
    {
        // Companion downloads can finish while the base stays unchanged.
        old.anima_missing = old.layout.map(|layout| layout.missing(path, root));
        return old;
    }
    checked.layout = Layout::inspect(path);
    checked.anima_missing = checked.layout.map(|layout| layout.missing(path, root));
    if !releases.iter().any(|(size, _)| *size == meta.len()) {
        return checked;
    }
    if let Ok(mut file) = fs::File::open(path) {
        let mut hash = Sha256::new();
        if std::io::copy(&mut file, &mut hash).ok() == checked.size
            && file.metadata().and_then(|m| m.modified()).ok() == checked.modified
        {
            let actual = format!("{:x}", hash.finalize());
            checked.reference = releases
                .iter()
                .any(|(size, sha)| *size == meta.len() && *sha == actual);
        }
    }
    checked
}

#[derive(Default)]
struct Entry {
    path: PathBuf,
    generation: u64,
    pending: bool,
    result: Option<Checked>,
    next: f64,
}
#[derive(Default)]
pub(crate) struct Files {
    entries: [Entry; 4],
    #[cfg(test)]
    pub test_releases: Option<&'static [(u64, &'static str)]>,
}
impl Files {
    fn releases(&self) -> &'static [(u64, &'static str)] {
        #[cfg(test)]
        if let Some(releases) = self.test_releases {
            return releases;
        }
        RELEASES
    }
    pub(super) fn accept(&mut self, slot: Slot, generation: u64, result: Checked) {
        let entry = &mut self.entries[slot as usize];
        if entry.generation == generation {
            entry.pending = false;
            entry.result = Some(result);
        }
    }
    #[cfg(test)]
    pub(crate) fn fixture(&mut self, path: &Path, releases: &'static [(u64, &'static str)]) {
        self.test_releases = Some(releases);
        let e = &mut self.entries[Slot::Model as usize];
        e.path = path.into();
        e.result = Some(check(path, path, Slot::Model, None, releases));
    }
}
impl Studio {
    fn selected_path(&self, slot: Slot) -> &Path {
        match slot {
            Slot::Model => &self.s.gen_settings.model,
            Slot::Renderer => &self.s.workers.renderer,
            Slot::Trainer => &self.s.workers.trainer,
            Slot::Training => self
                .s
                .training
                .checkpoint
                .as_deref()
                .unwrap_or(Path::new("")),
        }
    }
    pub(crate) fn checked(&self, slot: Slot) -> Option<Checked> {
        let e = &self.files.entries[slot as usize];
        if e.path == self.selected_path(slot) {
            e.result
        } else {
            None
        }
    }
    pub(crate) fn file_state(&self, slot: Slot) -> &'static str {
        match self.checked(slot) {
            None => "Checking",
            Some(c) if c.size.is_some() => "Active",
            _ => "Unavailable",
        }
    }
    pub(crate) fn missing(&self, slot: Slot) -> bool {
        self.checked(slot).is_some_and(|r| r.size.is_none())
    }
    pub(crate) fn reference_available(&self, model: &Path) -> bool {
        model == self.selected_path(Slot::Model)
            && self.checked(Slot::Model).is_some_and(|r| r.reference)
    }
    pub(crate) fn recheck(&mut self, slot: Slot) {
        let e = &mut self.files.entries[slot as usize];
        e.next = 0.;
        self.ctx.request_repaint();
    }
    pub(super) fn check_files(&mut self) {
        let now = self.ctx.input(|i| i.time);
        for slot in [Slot::Renderer, Slot::Trainer, Slot::Model, Slot::Training] {
            let path = self.selected_path(slot);
            let entry = &self.files.entries[slot as usize];
            if path == entry.path
                && (path.as_os_str().is_empty() || entry.pending || entry.next > now)
            {
                continue;
            }
            let path = path.to_owned();
            let e = &mut self.files.entries[slot as usize];
            if e.path != path {
                e.result = None;
                e.path.clone_from(&path);
            }
            e.generation = e.generation.wrapping_add(1);
            e.pending = !path.as_os_str().is_empty();
            if !e.pending {
                continue;
            }
            let generation = e.generation;
            let previous = e.result;
            let delay = if previous.is_some_and(|r| r.size.is_some()) {
                30.
            } else {
                5.
            };
            e.next = now + delay;
            self.ctx
                .request_repaint_after(Duration::from_secs_f64(delay));
            let root = self.root.clone();
            let releases = self.files.releases();
            self.spawn(move || {
                Ok(Msg::FileChecked(
                    slot,
                    generation,
                    check(&path, &root, slot, previous, releases),
                ))
            });
        }
        if self.s.gen_settings.character.is_some()
            && !self.reference_available(&self.s.gen_settings.model)
            && (self.files.releases().is_empty() || self.checked(Slot::Model).is_some())
        {
            self.s.gen_settings.character = None;
            self.mark_changed();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(crate) const TEST_MODELS: &[(u64, &str)] = &[(
        3,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )];
    #[test]
    fn identity_requires_published_bytes_and_selected_file() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), root.path().into(), Instant::now())?;
        let p = root.path().join("BNO.safetensors");
        app.s.gen_settings.model = p.clone();
        fs::write(&p, b"abc")?;
        app.files.fixture(&p, RELEASES);
        assert!(!app.reference_available(&p));
        app.files.fixture(&p, TEST_MODELS);
        assert!(app.reference_available(&p));
        app.s.gen_settings.model = "another.safetensors".into();
        assert!(!app.reference_available(&p));
        fs::write(&p, b"xyz")?;
        assert!(!check(&p, root.path(), Slot::Model, None, TEST_MODELS).reference);
        Ok(())
    }
    #[test]
    fn stale_checks_and_missing_files_do_not_report_ready() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
        let p = dir.path().join("unplugged");
        app.s.workers.renderer = p.clone();
        app.check_files();
        tests_support(&mut app)?;
        assert!(app.missing(Slot::Renderer));
        app.files.accept(
            Slot::Renderer,
            0,
            Checked {
                size: Some(3),
                ..Default::default()
            },
        );
        assert!(app.missing(Slot::Renderer));
        fs::write(&p, b"abc")?;
        app.recheck(Slot::Renderer);
        app.check_files();
        tests_support(&mut app)?;
        assert!(!app.missing(Slot::Renderer));
        assert_eq!(app.s.workers.renderer, p);
        Ok(())
    }
    fn tests_support(app: &mut Studio) -> Result<()> {
        super::super::tests::spin(app, |a| !a.files.entries[Slot::Renderer as usize].pending)
    }
}
