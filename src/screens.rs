//! Headless layout checks for machines without a display. Test-only software
//! rasterizer for the app's egui meshes, including font atlas updates, clipped
//! panels, bilinear sampling and additive light. No production dependencies.
use crate::app::{Page, Studio};
use anyhow::{Result, ensure};
use bop_not_slop::catalog::{self, Kind};
use eframe::egui::{
    ColorImage, Context, ImageData, Pos2, RawInput, Rect, TextureId, Vec2,
    epaint::{Primitive, Vertex},
    pos2, vec2,
};
use std::{collections::HashMap, fs, path::PathBuf, time::Instant};

type Atlas = HashMap<TextureId, ColorImage>;

fn texel(image: &ColorImage, uv: Pos2) -> [f32; 4] {
    let [w, h] = image.size;
    let x = (uv.x * w as f32 - 0.5).clamp(0., (w - 1) as f32);
    let y = (uv.y * h as f32 - 0.5).clamp(0., (h - 1) as f32);
    let x0 = x as usize;
    let y0 = y as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let (dx, dy) = (x.fract(), y.fract());
    let a = image[(x0, y0)].to_array();
    let b = image[(x1, y0)].to_array();
    let c = image[(x0, y1)].to_array();
    let d = image[(x1, y1)].to_array();
    std::array::from_fn(|i| {
        let top = (1. - dx) * a[i] as f32 + dx * b[i] as f32;
        let bottom = (1. - dx) * c[i] as f32 + dx * d[i] as f32;
        ((1. - dy) * top + dy * bottom) / 255.
    })
}

fn edge(a: Pos2, b: Pos2, p: Pos2) -> f32 {
    (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
}

fn covers(a: Pos2, b: Pos2, e: f32) -> bool {
    // Sample each shared edge once to prevent a diagonal seam.
    e > 0. || (e == 0. && (b.y < a.y || (a.y == b.y && b.x > a.x)))
}

fn triangle(
    dst: &mut image::RgbImage,
    clip: Rect,
    texture: &ColorImage,
    [a, mut b, mut c]: [Vertex; 3],
) {
    let area = edge(a.pos, b.pos, c.pos);
    if area.abs() < 0.0001 {
        return;
    }
    if area < 0. {
        std::mem::swap(&mut b, &mut c);
    }
    let inv = 1. / area.abs();
    let [ca, cb, cc] = [a, b, c].map(|v| v.color.to_array().map(f32::from));
    let min = a.pos.min(b.pos).min(c.pos).max(clip.min);
    let max = a.pos.max(b.pos).max(c.pos).min(clip.max);
    let solid = a.uv == Pos2::ZERO && b.uv == Pos2::ZERO && c.uv == Pos2::ZERO;
    for y in min.y.floor() as u32..(max.y.ceil() as u32).min(dst.height()) {
        for x in min.x.floor() as u32..(max.x.ceil() as u32).min(dst.width()) {
            let p = pos2(x as f32 + 0.5, y as f32 + 0.5);
            let u = edge(b.pos, c.pos, p);
            let v = edge(c.pos, a.pos, p);
            let w = edge(a.pos, b.pos, p);
            if !covers(b.pos, c.pos, u) || !covers(c.pos, a.pos, v) || !covers(a.pos, b.pos, w) {
                continue;
            }
            let (u, v, w) = (u * inv, v * inv, w * inv);
            let tex = if solid {
                [1.; 4]
            } else {
                texel(
                    texture,
                    pos2(
                        u * a.uv.x + v * b.uv.x + w * c.uv.x,
                        u * a.uv.y + v * b.uv.y + w * c.uv.y,
                    ),
                )
            };
            let src = |i: usize| (ca[i] * u + cb[i] * v + cc[i] * w) * tex[i];
            let weight = 1. - src(3) / 255.;
            let pixel = dst.get_pixel_mut(x, y);
            for (i, out) in pixel.0.iter_mut().enumerate() {
                *out = (src(i) + f32::from(*out) * weight).round() as u8;
            }
        }
    }
}

fn render(app: &mut Studio, size: Vec2) -> Result<image::RgbImage> {
    let ctx = app.ctx.clone();
    let mut atlas = Atlas::new();
    let mut screen = image::RgbImage::new(size.x as u32, size.y as u32);
    // Give scroll areas, side panels and text wraps time to settle before drawing.
    for frame in 0..3 {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            time: Some(frame as f64 / 60.),
            ..Default::default()
        };
        let out = ctx.run(input, |cx| app.draw(cx));
        for (id, delta) in out.textures_delta.set {
            let ImageData::Color(source) = delta.image;
            if let Some([x, y]) = delta.pos {
                let dest = atlas.get_mut(&id).expect("missing base texture");
                for (row, data) in source.pixels.chunks(source.width()).enumerate() {
                    let first = (y + row) * dest.width() + x;
                    dest.pixels[first..first + data.len()].copy_from_slice(data);
                }
            } else {
                atlas.insert(id, (*source).clone());
            }
        }
        if frame == 2 {
            ensure!(out.pixels_per_point == 1.);
            let meshes = ctx.tessellate(out.shapes, out.pixels_per_point);
            ensure!(!meshes.is_empty(), "empty UI");
            for primitive in meshes {
                let Primitive::Mesh(mesh) = primitive.primitive else {
                    anyhow::bail!("Unsupported custom paint callback")
                };
                let texture = &atlas[&mesh.texture_id];
                for tri in mesh.indices.chunks_exact(3) {
                    let points = [0, 1, 2].map(|k| mesh.vertices[tri[k] as usize]);
                    triangle(&mut screen, primitive.clip_rect, texture, points);
                }
            }
        }
        for id in out.textures_delta.free {
            atlas.remove(&id);
        }
    }
    ensure!(
        screen.pixels().any(|p| p[0] > 180),
        "screen has no visible text"
    );
    Ok(screen)
}

#[test]
#[ignore = "write headless PNGs to BOP_SCREEN_DIR"]
fn capture() -> Result<()> {
    let dir = std::env::var_os("BOP_SCREEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("bop-screens"));
    fs::create_dir_all(&dir)?;
    let online = std::env::var_os("BOP_SCREEN_ONLINE").is_some();
    let models = if online {
        catalog::search("Civitai", "", "All", Kind::Lora, None)?
    } else {
        Vec::new()
    };
    let pages = [
        Page::Discover,
        Page::Library,
        Page::Setup,
        Page::Create,
        Page::Train,
        Page::History,
        Page::Queue,
    ];
    for (suffix, size) in [("", vec2(1360., 850.)), ("-compact", vec2(900., 620.))] {
        for page in pages {
            let temp = tempfile::tempdir()?;
            let ctx = Context::default();
            let mut app = Studio::new(&ctx, temp.path().to_path_buf(), Instant::now())?;
            app.s.page = page;
            let name = format!("{page:?}{suffix}").to_lowercase();
            let file = dir.join(format!("{name}.png"));
            render(&mut app, size)?.save(&file)?;
            eprintln!("Rendered {}", file.display());
        }
        if online {
            let temp = tempfile::tempdir()?;
            let ctx = Context::default();
            let mut app = Studio::new(&ctx, temp.path().to_path_buf(), Instant::now())?;
            app.models = models.clone();
            render(&mut app, size)?.save(dir.join(format!("catalog{suffix}.png")))?;
        }
    }
    Ok(())
}

/// CPU-side frame preparation in the real Discover view. GPU presentation and
/// the software screenshot rasterizer are deliberately excluded.
#[test]
#[ignore = "host-dependent timing with 10,000 synthetic records"]
fn frame_timing() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let start = Instant::now();
    let ctx = Context::default();
    let mut app = Studio::new(&ctx, temp.path().to_path_buf(), start)?;
    let startup = start.elapsed();
    app.models = (0..10_000)
        .map(|i| {
            let mut model = catalog::Model::default();
            model.name = format!("Watercolor {i}");
            model.family = "SDXL 1.0".into();
            model.source = "Civitai".into();
            model.kind = Kind::Lora;
            model.sha256 = format!("{i:064x}");
            model
        })
        .collect();
    app.query = "watercolor".into();
    for list in [false, true] {
        app.s.view.list = list;
        let mut frames = Vec::with_capacity(100);
        for i in 0..105 {
            let start = Instant::now();
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1360., 850.))),
                time: Some((i + if list { 105 } else { 0 }) as f64 / 60.),
                ..Default::default()
            };
            let out = ctx.run(input, |cx| app.draw(cx));
            let meshes = ctx.tessellate(out.shapes, out.pixels_per_point);
            ensure!(!meshes.is_empty());
            if i >= 5 {
                frames.push(start.elapsed());
            }
        }
        frames.sort();
        eprintln!(
            "Studio setup {:?}, 10k Discover list={list}, 100 frames p50 {:?}, p95 {:?}",
            startup, frames[49], frames[94]
        );
    }
    Ok(())
}
