//! Recovery for local workspace settings. Never silently overwrite a broken file.
//! Images and checkpoints live separately. Unattended jobs stay interrupted.
use super::*;
const PREVIOUS: &str = "studio.previous.json";
const CURRENT: &str = "studio.json";

pub(super) fn load(root: &Path) -> Result<(State, Option<String>)> {
    let path = root.join(CURRENT);
    let backup = root.join(PREVIOUS);
    if !path.exists() && !backup.exists() {
        return Ok((State::default(), None));
    }
    if path.exists() {
        let bytes = fs::read(&path).context("Can't read workspace. Check folder permissions.")?;
        match serde_json::from_slice::<State>(&bytes) {
            Ok(state) => {
                // Update the fallback once per launch. Later autosaves do not shorten
                // its lifetime or copy a large session on every change.
                let note = atomic_bytes(&backup, &bytes)
                    .err()
                    .map(|e| format!("Could not refresh the previous workspace. {e}"));
                return Ok((state, note));
            }
            Err(e) => {
                let previous=fs::read(&backup).with_context(||format!("Workspace is unreadable and no backup is available. Original preserved. {e}"))?;
                let state: State = serde_json::from_slice(&previous)
                    .context("No readable workspace found. Both copies preserved.")?;
                let name = format!("studio-damaged-{}.json", stamp());
                let mut kept = fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(root.join(&name))?;
                std::io::Write::write_all(&mut kept, &bytes)?;
                kept.sync_all()?;
                return Ok((
                    state,
                    Some(format!("Recovered the previous workspace. Kept {name}.")),
                ));
            }
        }
    }
    let state = serde_json::from_slice(&fs::read(&backup)?)?;
    Ok((state, Some("Recovered the previous workspace.".into())))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn damaged_workspace_kept_and_never_auto_requeues() -> Result<()> {
        let d = tempfile::tempdir()?;
        let mut s = State::default();
        s.gen_settings.prompt = "preserve this".into();
        s.jobs.push(Job::new(Task::TrainingBase, &[]));
        let p = d.path().join(CURRENT);
        fs::write(&p, serde_json::to_vec(&s)?)?;
        assert!(load(d.path())?.1.is_none());
        fs::write(&p, b"{broken")?;
        let app = Studio::new(&Context::default(), d.path().into(), Instant::now())?;
        assert_eq!(app.s.gen_settings.prompt, s.gen_settings.prompt);
        assert_eq!(app.s.jobs[0].status, Status::Interrupted);
        assert!(app.note.contains("Recovered"));
        assert!(fs::read_dir(d.path())?.flatten().any(|item| {
            item.file_name()
                .to_string_lossy()
                .starts_with("studio-damaged-")
                && fs::read(item.path()).unwrap() == b"{broken"
        }));
        assert_eq!(fs::read(&p)?, b"{broken");
        Ok(())
    }
    #[test]
    fn no_backup_never_resets_the_file() -> Result<()> {
        let d = tempfile::tempdir()?;
        fs::write(d.path().join(CURRENT), b"bad")?;
        assert!(load(d.path()).is_err());
        assert_eq!(fs::read(d.path().join(CURRENT))?, b"bad");
        Ok(())
    }
}
