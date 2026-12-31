//! Keep catalog I/O off the frame thread. Preserve damaged bytes before
//! restoring an older index or starting a new one. Never reset on an I/O error.
use super::*;
use std::io::Write;

const CURRENT: &str = "catalog.json";
const BACKUP: &str = "catalog.previous.json";
pub(super) type Loaded = (Vec<Model>, Option<String>);

fn damaged(root: &Path, raw: &[u8]) -> Result<PathBuf> {
    let mut file = tempfile::Builder::new()
        .prefix("catalog-damaged-")
        .suffix(".json")
        .tempfile_in(root)?;
    file.write_all(raw)?;
    file.as_file().sync_all()?;
    Ok(file.keep()?.1)
}

pub(super) fn load(root: &Path) -> Result<Loaded> {
    let path = root.join(CURRENT);
    let backup = root.join(BACKUP);
    let mut notice = None;
    match fs::read(&path) {
        Ok(raw) => match serde_json::from_slice::<Vec<Model>>(&raw) {
            Ok(items) => {
                if let Err(e) = atomic_bytes(&backup, &raw) {
                    notice = Some(format!("Could not refresh the library backup. {e}"));
                }
                return Ok((items, notice));
            }
            Err(_) => {
                let saved = damaged(root, &raw)?;
                notice = Some(format!("Kept the damaged index as {}.", filename(&saved)));
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    match fs::read(&backup) {
        Ok(raw) => {
            if let Ok(models) = serde_json::from_slice::<Vec<Model>>(&raw) {
                atomic_bytes(&path, &raw)?;
                return Ok((
                    models,
                    Some(format!(
                        "Recovered the previous library. {}",
                        notice.unwrap_or_default()
                    )),
                ));
            }
            damaged(root, &raw)?;
            notice = Some("Damaged library data was preserved.".to_owned());
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    if let Some(note) = notice {
        atomic_bytes(&path, b"[]")?;
        return Ok((
            vec![],
            Some(format!("Add model folders to rebuild the library. {note}")),
        ));
    }
    Ok((vec![], None))
}

#[derive(Default)]
pub(super) struct Writer {
    // One worker per active workspace. Drain bursts of provider replies into
    // one write and always finish the newest snapshot before releasing the lock.
    tx: Option<mpsc::Sender<(u64, Vec<Model>)>>,
    worker: Option<thread::JoinHandle<()>>,
    revision: u64,
    pub busy: bool,
}

impl Writer {
    fn start(&mut self, root: PathBuf, events: mpsc::Sender<Msg>, ctx: Context) -> Result<()> {
        let (tx, rx) = mpsc::channel::<(u64, Vec<Model>)>();
        let worker = thread::Builder::new()
            .name("library-save".into())
            .spawn(move || {
                while let Ok(first) = rx.recv() {
                    let (revision, items) = rx.try_iter().last().unwrap_or(first);
                    let result = (|| -> Result<()> {
                        let raw = serde_json::to_vec(&items)?;
                        atomic_bytes(&root.join(CURRENT), &raw)?;
                        if !root.join(BACKUP).try_exists()? {
                            atomic_bytes(&root.join(BACKUP), &raw)?;
                        }
                        Ok(())
                    })();
                    let _ = events.send(Msg::IndexSaved(revision, result));
                    ctx.request_repaint();
                }
            })?;
        self.tx = Some(tx);
        self.worker = Some(worker);
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Studio {
    pub(super) fn load_index(&mut self) {
        let root = self.root.clone();
        self.spawn(move || Ok(Msg::Loaded(load(&root))));
    }
    pub(super) fn persist_index(&mut self) {
        if !self.cache_ready {
            return;
        }
        if self.index.tx.is_none()
            && let Err(err) = self
                .index
                .start(self.root.clone(), self.tx.clone(), self.ctx.clone())
        {
            self.index_issue = Some(format!("Library changes are temporary. {err}"));
            return;
        }
        self.index.revision += 1;
        self.index.busy = self
            .index
            .tx
            .as_ref()
            .is_some_and(|tx| tx.send((self.index.revision, self.models.clone())).is_ok());
        if !self.index.busy {
            self.index_issue = Some("Could not save the library. Changes are temporary.".into());
            self.index.tx = None;
        }
    }
    pub(super) fn saved_index(&mut self, revision: u64, result: Result<()>) {
        if self.index.revision != revision {
            return;
        }
        self.index.busy = false;
        self.index_issue = result
            .err()
            .map(|e| format!("Library changes are temporary. {e:#}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn damaged_index_recovers_or_rebuilds_and_keeps_future_imports() -> Result<()> {
        for previous in [true, false] {
            let tmp = tempfile::tempdir()?;
            let root = tmp.path();
            let mut m = Model::default();
            m.name = "old".into();
            m.path = Some("old.safetensors".into());
            if previous {
                fs::write(root.join(BACKUP), serde_json::to_vec(&[m])?)?;
            }
            fs::write(root.join(CURRENT), b"{broken")?;
            let (items, note) = load(root)?;
            assert_eq!(items.len(), usize::from(previous));
            assert!(note.is_some());
            assert!(fs::read_dir(root)?.flatten().any(|p| {
                p.file_name()
                    .to_string_lossy()
                    .starts_with("catalog-damaged-")
                    && fs::read(p.path()).unwrap() == b"{broken"
            }));
            let mut app = Studio::new(&Context::default(), root.into(), Instant::now())?;
            super::super::tests::spin(&mut app, |a| a.cache_ready)?;
            for i in 0..4 {
                let mut m = Model::default();
                m.path = Some(format!("{i}.safetensors").into());
                m.source = "Local".into();
                app.merge(vec![m]);
            }
            drop(app);
            assert_eq!(load(root)?.0.len(), 4 + usize::from(previous));
        }
        Ok(())
    }
    #[test]
    fn read_failure_does_not_reset_the_index() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join(CURRENT);
        fs::create_dir(&path)?;
        assert!(load(tmp.path()).is_err());
        assert!(path.is_dir());
        Ok(())
    }
}
