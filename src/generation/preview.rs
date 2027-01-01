//! Render progress is ephemeral. Never queue frames behind a busy UI or
//! treat a partially written preview as the final output.
use image::{ImageFormat, ImageReader, RgbImage};
use std::{
    fs,
    io::Cursor,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

pub(super) const MAX_EDGE: u32 = 1024;

#[derive(Default, Clone)]
pub struct StepPreviews(Arc<Mutex<Option<RgbImage>>>);

impl StepPreviews {
    pub fn take(&self) -> Option<RgbImage> {
        self.0.lock().ok()?.take()
    }

    pub(super) fn publish(&self, frame: RgbImage) {
        if let Ok(mut latest) = self.0.lock() {
            *latest = Some(frame);
        }
    }

    pub(super) fn watch(&self, path: &Path) -> impl FnMut() {
        let mut next = Instant::now();
        let mut seen = None;
        move || {
            let now = Instant::now();
            if now < next {
                return;
            }
            next = now + Duration::from_millis(60);
            let Ok(info) = path.symlink_metadata() else {
                return;
            };
            if !info.is_file() || info.len() > 4 * 1024 * 1024 {
                return;
            }
            let signature = (info.modified().ok(), info.len());
            if seen == Some(signature) {
                return;
            }
            if let Some(image) = read_preview(path) {
                seen = Some(signature);
                self.publish(image);
            }
        }
    }
}

fn read_preview(path: &Path) -> Option<RgbImage> {
    use std::io::Read;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(4 * 1024 * 1024)
        .read_to_end(&mut bytes)
        .ok()?;
    let mut reader = ImageReader::with_format(Cursor::new(bytes), ImageFormat::Png);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_EDGE);
    limits.max_image_height = Some(MAX_EDGE);
    limits.max_alloc = Some(16 * 1024 * 1024);
    reader.limits(limits);
    Some(reader.decode().ok()?.into_rgb8())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_are_bounded_and_never_replace_output() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("draft.png");
        let drafts = StepPreviews::default();
        fs::write(&path, b"\x89PNG")?;
        drafts.watch(&path)();
        assert!(drafts.take().is_none());
        RgbImage::new(1025, 1).save(&path)?;
        drafts.watch(&path)();
        assert!(drafts.take().is_none());
        for w in [32, 64] {
            RgbImage::new(w, 32).save(&path)?;
            drafts.watch(&path)();
        }
        assert_eq!(drafts.take().unwrap().dimensions(), (64, 32));
        assert!(drafts.take().is_none());
        assert!(!dir.path().join("result.png").exists());
        Ok(())
    }
}
