//! Export finished BNO renders. Work happens on the file picker thread.
//! Only the explicit recipe action should include generation settings.
use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageFormat, ImageReader, Rgb, RgbImage, codecs::jpeg::JpegEncoder};
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    WebP,
    Jpeg(u8),
    Tiff,
    Bmp,
}

impl Format {
    pub fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::WebP => "WebP",
            Self::Jpeg(_) => "JPEG",
            Self::Tiff => "TIFF",
            Self::Bmp => "BMP",
        }
    }

    pub fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Png => &["png"],
            Self::WebP => &["webp"],
            Self::Jpeg(_) => &["jpg", "jpeg"],
            Self::Tiff => &["tiff", "tif"],
            Self::Bmp => &["bmp"],
        }
    }

    // Only a filename explicitly selected in the native save dialog can
    // replace an existing export. Never replace the image used by History.
    pub fn destination(self, source: &Path, chosen: &Path) -> Result<PathBuf> {
        let ext = self.extensions();
        let mut path = chosen.to_owned();
        if let Some(extension) = chosen.extension().filter(|e| !e.is_empty()) {
            ensure!(
                ext.iter().any(|e| extension.eq_ignore_ascii_case(e)),
                "Use .{} for {} or select another format.",
                ext[0],
                self.label()
            );
        } else {
            path.set_extension(ext[0]);
            ensure!(
                !path.try_exists()?,
                "The file already exists. Select it explicitly to replace it."
            );
        }
        if path.try_exists()? {
            ensure!(
                source.canonicalize()? != path.canonicalize()?,
                "Choose another name to keep the original in History."
            );
        }
        Ok(path)
    }

    pub fn save(self, source: &Path, chosen: &Path) -> Result<PathBuf> {
        let path = self.destination(source, chosen)?;
        self.encode(source, path, Some(chosen))
    }

    /// Explicit quick export. Never replace other images, including concurrent exports.
    pub fn save_copy(self, source: &Path, dir: &Path) -> Result<PathBuf> {
        std::fs::create_dir_all(dir).context("Could not create the BNO pictures folder")?;
        let stem = source
            .file_stem()
            .context("Missing image name")?
            .to_string_lossy();
        let name = format!("BNO {stem}.{}", self.extensions()[0]);
        self.encode(source, dir.join(name), None)
    }

    fn encode(self, source: &Path, path: PathBuf, chosen: Option<&Path>) -> Result<PathBuf> {
        let dir = path.parent().context("Choose an output folder.")?;
        let mut input = ImageReader::open(source)?.with_guessed_format()?;
        ensure!(
            input.format() == Some(ImageFormat::Png),
            "Expected a finished PNG render."
        );
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(4096);
        limits.max_image_height = Some(4096);
        limits.max_alloc = Some(256 * 1024 * 1024);
        input.limits(limits);
        let image = input.decode()?;
        let mut tmp = NamedTempFile::new_in(dir)?;
        {
            let mut out = BufWriter::new(tmp.as_file_mut());
            match self {
                Self::Jpeg(q) => {
                    ensure!(
                        (1..=100).contains(&q),
                        "Choose a JPEG quality from 1 to 100."
                    );
                    JpegEncoder::new_with_quality(&mut out, q).encode_image(&flatten(image))?;
                }
                Self::Png => image.write_to(&mut out, ImageFormat::Png)?,
                Self::WebP => image.write_to(&mut out, ImageFormat::WebP)?,
                Self::Bmp => image.write_to(&mut out, ImageFormat::Bmp)?,
                Self::Tiff => image.write_to(&mut out, ImageFormat::Tiff)?,
            }
            out.flush()?;
        }
        tmp.as_file().sync_all()?;
        if chosen == Some(path.as_path()) {
            tmp.persist(&path)?;
        } else if chosen.is_some() {
            tmp.persist_noclobber(&path)?;
        } else {
            let stem = path
                .file_stem()
                .context("Missing image name")?
                .to_string_lossy();
            let mut candidate = path.clone();
            for n in 2..=10_000 {
                match tmp.persist_noclobber(&candidate) {
                    Ok(_) => return Ok(candidate),
                    Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists => {
                        tmp = err.file;
                        candidate = dir.join(format!("{stem} ({n}).{}", self.extensions()[0]));
                    }
                    Err(err) => return Err(err.into()),
                }
            }
            anyhow::bail!("Too many copies. Choose a different name in the save dialog.");
        }
        Ok(path)
    }
}

// JPEG has no alpha channel. Composite onto white without revealing hidden RGB.
fn flatten(image: DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba[(x, y)].0;
        Rgb([r, g, b].map(|c| 255 - (((255 - u16::from(c)) * u16::from(a) + 127) / 255) as u8))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use std::fs;

    #[test]
    fn lossless_exports_preserve_pixels_and_strip_recipe() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("render.png");
        let frame = RgbaImage::from_fn(31, 29, |x, y| {
            Rgba([x as u8, 99, y as u8, (x * 8 + 1) as u8])
        });
        {
            let mut png = png::Encoder::new(fs::File::create(&source)?, 31, 29);
            png.set_color(png::ColorType::Rgba);
            png.add_text_chunk("parameters".into(), "private prompt".into())?;
            png.write_header()?.write_image_data(&frame)?;
        }
        let original = fs::read(&source)?;
        for (export, kind) in [
            (Format::Png, ImageFormat::Png),
            (Format::WebP, ImageFormat::WebP),
            (Format::Tiff, ImageFormat::Tiff),
            (Format::Bmp, ImageFormat::Bmp),
        ] {
            let path = export.save(&source, &dir.path().join("Art 風"))?;
            let bytes = fs::read(&path)?;
            assert_eq!(image::guess_format(&bytes)?, kind);
            assert!(!bytes.windows(14).any(|w| w == b"private prompt"));
            assert_eq!(image::open(&path)?.to_rgba8(), frame);
        }
        assert_eq!(fs::read(&source)?, original);
        Ok(())
    }

    #[test]
    fn pictures_export_keeps_existing_files_and_concurrent_copies() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().join("Pictures/BNO");
        let source = tmp.path().join("123.png");
        RgbImage::new(4, 4).save(&source)?;
        let original = Format::WebP.save_copy(&source, &dir)?;
        fs::write(&original, b"another image")?;
        let save = || Format::WebP.save_copy(&source, &dir);
        let (a, b) = std::thread::scope(|scope| {
            let first = scope.spawn(save);
            (save(), first.join().unwrap())
        });
        let (a, b) = (a?, b?);
        assert_ne!(a, b);
        assert_eq!(image::open(a)?.to_rgb8(), image::open(b)?.to_rgb8());
        assert_eq!(fs::read(original)?, b"another image");
        Ok(())
    }

    #[test]
    fn jpeg_quality_and_alpha() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("source.png");
        RgbaImage::from_fn(64, 48, |x, y| {
            if x < 16 {
                Rgba([90, 10, 0, 0])
            } else {
                Rgba([(x * y) as u8, 30, 165, 255])
            }
        })
        .save(&src)?;
        let path = dir.path().join("sample.JPEG");
        Format::Jpeg(95).save(&src, &path)?;
        let first = fs::read(&path)?;
        let decoded = image::open(&path)?.to_rgb8();
        assert_eq!(decoded.dimensions(), (64, 48));
        assert!(decoded[(2, 2)].0.into_iter().all(|v| v > 250));
        Format::Jpeg(30).save(&src, &path)?;
        assert_ne!(fs::read(&path)?, first);
        Ok(())
    }

    #[test]
    fn rejected_exports_preserve_existing_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("original.png");
        RgbImage::new(3, 3).save(&src)?;
        let out = dir.path().join("previous.jpg");
        fs::write(&out, b"saved")?;
        assert!(Format::WebP.save(&src, &out).is_err());
        assert!(Format::Png.save(&src, &src).is_err());
        assert!(Format::Jpeg(101).save(&src, &out).is_err());
        assert!(
            Format::Jpeg(90)
                .save(&src, &dir.path().join("previous"))
                .is_err()
        );
        assert_eq!(fs::read(&out)?, b"saved");
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
        Ok(())
    }
}
