//! Preprocess each source once per crop and resolution. The cache holds image
//! pixels only. Captions, goals, trigger words and training steps are independent.
use super::{Sample, Training};
use anyhow::{Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, imageops::FilterType};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufReader, BufWriter, Cursor, Read, Seek, Write},
    path::Path,
};
use tempfile::NamedTempFile;

pub(super) fn normalize(point: f32) -> f32 {
    if point.is_finite() {
        point.clamp(0., 1.)
    } else {
        0.5
    }
}

/// Square [left, top, width, height] in oriented pixel coordinates. Move the
/// center toward the focal point as far as the edges of the image permit.
pub fn crop(width: u32, height: u32, focal: [f32; 2]) -> [u32; 4] {
    let edge = width.min(height);
    let start = |len: u32, point: f32| {
        (f64::from(normalize(point)) * f64::from(len) - f64::from(edge) / 2.)
            .clamp(0., f64::from(len - edge)) as u32
    };
    [start(width, focal[0]), start(height, focal[1]), edge, edge]
}

/// A batch of one can use any of these aspect ratios. Respect the same
/// activation budget as the requested square, even at the minimum size.
pub fn bucket(width: u32, height: u32, size: u32) -> [u32; 2] {
    let ratio = f64::from(width.max(1)) / f64::from(height.max(1));
    let budget = f64::from(size).powi(2);
    let mut best = [size, size];
    let mut cost = f64::INFINITY;
    for w in (128u32..=1024).step_by(64) {
        for h in (128u32..=1024).step_by(64) {
            let pixels = f64::from(w * h);
            if pixels > budget {
                break;
            }
            let error = (f64::from(w) / f64::from(h) / ratio).ln().abs();
            // Avoid heavily downsampling just to save the final sliver of a crop.
            let next = error + 0.22 * (budget / pixels).ln();
            if next < cost {
                best = [w, h];
                cost = next;
            }
        }
    }
    best
}

impl Training {
    pub fn frame(&self, width: u32, height: u32, focal: [f32; 2]) -> [u32; 4] {
        if !self.buckets {
            return crop(width, height, focal);
        }
        let [w, h] = bucket(width, height, self.effective_size());
        let extent = |n: u32, a: u32, b: u32, max: u32| {
            ((f64::from(n) * f64::from(a) / f64::from(b)).round() as u32).clamp(1, max.max(1))
        };
        let cw = extent(height, w, h, width);
        let ch = extent(width, h, w, height);
        let start = |len: u32, span: u32, point: f32| {
            (f64::from(normalize(point)) * f64::from(len) - f64::from(span) * 0.5)
                .clamp(0., f64::from(len.saturating_sub(span))) as u32
        };
        [
            start(width, cw, focal[0]),
            start(height, ch, focal[1]),
            cw,
            ch,
        ]
    }
}

fn regular(path: &Path) -> Result<File> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "Expected a regular image file."
    );
    let file = File::open(path)?;
    ensure!(file.metadata()?.is_file(), "Cannot read image.");
    Ok(file)
}

fn hash(file: &mut File) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        hash.update(&chunk[..n]);
    }
    Ok(hash.finalize().into())
}

/// Report (first occurrence, duplicate). This is a suggestion only. Images are
/// never removed, and only potential matches need to be read in full.
pub(super) fn duplicates(samples: &[Sample]) -> Vec<(usize, usize)> {
    let mut counts = HashSet::new();
    let mut candidates = HashSet::new();
    let keys: Vec<_> = samples
        .iter()
        .map(|sample| {
            let meta = sample.path.symlink_metadata().ok()?;
            if !meta.is_file() {
                return None;
            }
            let key = (meta.len(), sample.width, sample.height);
            if !counts.insert(key) {
                candidates.insert(key);
            }
            Some(key)
        })
        .collect();
    let mut seen = HashMap::new();
    let mut matches = Vec::new();
    for (i, (sample, key)) in samples.iter().zip(keys).enumerate() {
        if !key.is_some_and(|k| candidates.contains(&k)) {
            continue;
        }
        let Ok(digest) = regular(&sample.path).and_then(|mut file| hash(&mut file)) else {
            continue;
        };
        let first = *seen.entry(digest).or_insert(i);
        if first != i {
            matches.push((first, i));
        }
    }
    matches
}

fn render(
    decoder: impl ImageDecoder,
    [width, height]: [u32; 2],
    area: [u32; 4],
    orientation: image::metadata::Orientation,
) -> Result<Vec<u8>> {
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let [x, y, w, h] = area;
    let square = image.crop_imm(x, y, w, h);
    drop(image);
    let square = square.resize_exact(width, height, FilterType::Lanczos3);
    // Keep alpha handling identical to existing training datasets.
    let rgb = if square.color().has_alpha() {
        let mut rgb = image::RgbImage::from_pixel(width, height, image::Rgb([255; 3]));
        for (pixel, rgba) in rgb.pixels_mut().zip(square.to_rgba8().pixels()) {
            let alpha = u16::from(rgba[3]);
            for ch in 0..3 {
                pixel[ch] = ((u16::from(rgba[ch]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
            }
        }
        rgb
    } else {
        square.into_rgb8()
    };
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::Png)?;
    Ok(buf.into_inner())
}

fn checksum(key: &str, bytes: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(key.as_bytes())
        .chain_update(bytes)
        .finalize()
        .into()
}

fn cached(path: &Path, key: &str, [width, height]: [u32; 2]) -> Result<Vec<u8>> {
    let mut file = regular(path)?;
    let mut expected = [0; 32];
    file.read_exact(&mut expected)?;
    let max = 4 * u64::from(width) * u64::from(height) + 65536;
    let mut data = Vec::new();
    file.take(max + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 <= max && checksum(key, &data) == expected,
        "Corrupt training cache"
    );
    let reader = ImageReader::with_format(Cursor::new(&data), ImageFormat::Png);
    ensure!(
        reader.into_dimensions()? == (width, height),
        "Wrong cached dimensions"
    );
    Ok(data)
}

fn save(cache: &Path, path: &Path, key: &str, data: &[u8]) -> Result<()> {
    let mut temp = NamedTempFile::new_in(cache)?;
    temp.write_all(&checksum(key, data))?;
    temp.write_all(data)?;
    // A concurrent run can win the race. Never replace existing files or links.
    temp.persist_noclobber(path)?;
    Ok(())
}

pub(super) fn prepare_image(
    src: &Path,
    dest: &Path,
    settings: &Training,
    focal: [f32; 2],
    cache: &Path,
) -> Result<()> {
    let size = settings.effective_size();
    ensure!((1..=1024).contains(&size), "Invalid training resolution");
    let mut file = regular(src)?;
    let digest = hash(&mut file)?;
    file.rewind()?;
    let mut reader = ImageReader::new(BufReader::new(file)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(384 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let (mut width, mut height) = decoder.dimensions();
    ensure!(
        width > 0 && height > 0 && u64::from(width) * u64::from(height) <= 48_000_000,
        "Image must be at most 48 megapixels"
    );
    let orientation = decoder.orientation()?;
    if matches!(
        orientation,
        image::metadata::Orientation::Rotate90
            | image::metadata::Orientation::Rotate270
            | image::metadata::Orientation::Rotate90FlipH
            | image::metadata::Orientation::Rotate270FlipH
    ) {
        std::mem::swap(&mut width, &mut height);
    }
    let area = settings.frame(width, height, focal);
    let shape = if settings.buckets {
        bucket(width, height, size)
    } else {
        [size, size]
    };
    // Key the actual crop rectangle so equivalent focal points reuse pixels.
    let mut hasher = Sha256::new()
        .chain_update(b"bno-rgb-lanczos-v1")
        .chain_update(digest)
        .chain_update(size.to_le_bytes());
    if settings.buckets {
        hasher.update(b"bucket");
        for v in shape {
            hasher.update(v.to_le_bytes());
        }
    }
    for v in area {
        hasher.update(v.to_le_bytes());
    }
    let key = format!("{:x}", hasher.finalize());
    let path = cache.join(format!("{key}.tile"));
    let enabled =
        fs::create_dir_all(cache).is_ok() && cache.symlink_metadata().is_ok_and(|m| m.is_dir());
    let data = if enabled && let Ok(hit) = cached(&path, &key, shape) {
        hit
    } else {
        let data = render(decoder, shape, area, orientation)?;
        // A read-only, occupied or full cache must not break dataset staging.
        if enabled {
            let _ = save(cache, &path, &key, &data);
        }
        data
    };
    if settings.masks {
        let mask = super::subject::estimate(src, area, shape, orientation, focal)?;
        let mut out = BufWriter::new(File::create_new(dest.with_extension("mask"))?);
        mask.write_to(&mut out, ImageFormat::Png)?;
        out.flush()?;
    }
    File::create_new(dest)?.write_all(&data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn focal_region_stays_inside_photo() {
        assert_eq!(crop(101, 50, [0.5; 2]), [25, 0, 50, 50]);
        assert_eq!(crop(100, 50, [-1.0, 0.0]), [0, 0, 50, 50]);
        assert_eq!(crop(30, 80, [0.0, 1.0]), [0, 50, 30, 30]);
        assert_eq!(crop(30, 80, [0.0, f32::NAN]), [0, 25, 30, 30]);
    }

    #[test]
    fn reuses_effective_crop_and_invalidates_on_content_change() -> Result<()> {
        let root = tempfile::tempdir()?;
        let p = root.path();
        let cache = p.join("cache");
        let src = p.join("a.png");
        let color = |x: u32, _| {
            if x < 32 {
                Rgb([255u8, 0, 0])
            } else {
                Rgb([0u8, 0, 255])
            }
        };
        RgbImage::from_fn(64, 32, color).save(&src)?;
        let stage = |name: &str, size, x| {
            prepare_image(
                &src,
                &p.join(name),
                &Training {
                    size,
                    ..Training::default()
                },
                [x, 0.5],
                &cache,
            )
        };
        stage("left.png", 32, 0.)?;
        stage("left-again.png", 32, 0.1)?;
        assert_eq!(fs::read_dir(&cache)?.count(), 1);
        assert_eq!(
            fs::read(p.join("left.png"))?,
            fs::read(p.join("left-again.png"))?
        );
        let entry = fs::read_dir(&cache)?.next().unwrap()?.path();
        let key = entry.file_stem().unwrap().to_str().unwrap();
        assert!(cached(&entry, key, [32; 2]).is_ok());
        fs::write(&entry, b"broken")?;
        stage("recovered.png", 32, 0.)?;
        assert_eq!(
            fs::read(p.join("left.png"))?,
            fs::read(p.join("recovered.png"))?
        );
        stage("right.png", 32, 1.)?;
        assert_ne!(
            fs::read(p.join("left.png"))?,
            fs::read(p.join("right.png"))?
        );
        stage("smaller.png", 16, 1.)?;
        assert_eq!(image::image_dimensions(p.join("smaller.png"))?, (16, 16));
        RgbImage::from_pixel(64, 32, Rgb([0u8, 255, 0])).save(&src)?;
        stage("green.png", 32, 1.)?;
        assert_eq!(fs::read_dir(&cache)?.count(), 4);
        assert_eq!(
            image::open(p.join("green.png"))?.to_rgb8()[(0, 0)],
            Rgb([0, 255, 0])
        );
        assert!(stage("green.png", 32, 0.).is_err());
        Ok(())
    }

    #[test]
    fn identical_files_point_to_first_scan_index() -> Result<()> {
        let root = tempfile::tempdir()?;
        let paths: Vec<_> = (0..4).map(|i| root.path().join(i.to_string())).collect();
        for (index, path) in paths.iter().enumerate() {
            fs::write(path, if index == 1 { b"abcd" } else { b"dcba" })?;
        }
        let samples: Vec<_> = paths
            .into_iter()
            .map(|path| Sample {
                path,
                caption: None,
                width: 4,
                height: 4,
            })
            .collect();
        assert_eq!(duplicates(&samples), vec![(0, 2), (0, 3)]);
        Ok(())
    }
}
