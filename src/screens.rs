//! Headless layout checks for machines without a display. Test-only software
//! rasterizer for the app's egui meshes, including font atlas updates, clipped
//! panels, bilinear sampling and additive light. No production dependencies.
use crate::app::{Page, Studio};
use anyhow::{Result, ensure};
use bop_not_slop::catalog::{self, Kind};
use eframe::egui::{
    ColorImage, Context, Event, ImageData, Modifiers, MouseWheelUnit, PointerButton, Pos2,
    RawInput, Rect, Shape, TextureId, Vec2,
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
    render_when(app, size, |_| true)
}

// Background checks can take more than two frames, especially on a busy host.
// Give egui one extra frame to lay out the newly visible controls.
fn render_when(
    app: &mut Studio,
    size: Vec2,
    ready: impl Fn(&Studio) -> bool,
) -> Result<image::RgbImage> {
    render_after(app, size, ready, &[])
}

#[derive(Clone, Copy)]
enum Action {
    Click(&'static str),
    Scroll(f32),
}

fn render_after(
    app: &mut Studio,
    size: Vec2,
    ready: impl Fn(&Studio) -> bool,
    actions: &[Action],
) -> Result<image::RgbImage> {
    let mut events = vec![];
    let mut ready_last_frame = false;
    let ctx = app.ctx.clone();
    let mut atlas = Atlas::new();
    let mut screen = image::RgbImage::new(size.x as u32, size.y as u32);
    // Give scroll areas, side panels and text wraps time to settle before drawing.
    let start = Instant::now();
    for frame in 0_usize.. {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            time: Some(frame as f64 / 60.),
            events: std::mem::take(&mut events),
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
        // Allow the sidebar's smooth scrolling to settle between inputs.
        if frame >= 2
            && (frame - 2).is_multiple_of(20)
            && let Some(action) = actions.get((frame - 2) / 20)
        {
            match *action {
                Action::Click(label) => {
                    let pos = out
                        .shapes
                        .iter()
                        .find_map(|shape| match &shape.shape {
                            Shape::Text(t) if t.galley.text().starts_with(label) => {
                                Some(t.pos + t.galley.mesh_bounds.center().to_vec2())
                            }
                            _ => None,
                        })
                        .ok_or_else(|| anyhow::anyhow!("Missing control {label}"))?;
                    events.push(Event::PointerMoved(pos));
                    for pressed in [true, false] {
                        events.push(Event::PointerButton {
                            pos,
                            button: PointerButton::Primary,
                            pressed,
                            modifiers: Modifiers::NONE,
                        });
                    }
                }
                Action::Scroll(dy) => {
                    events.push(Event::PointerMoved(pos2(size.x - 55., 140.)));
                    events.push(Event::MouseWheel {
                        unit: MouseWheelUnit::Point,
                        delta: vec2(0., -dy),
                        modifiers: Modifiers::NONE,
                    });
                }
            }
        }
        let settled =
            frame > actions.len() * 20 && app.pending == 0 && !app.loading_covers() && ready(app);
        if frame >= 2 && settled && ready_last_frame {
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
            break;
        }
        ready_last_frame = settled;
        if frame >= 2 {
            ensure!(
                start.elapsed().as_secs() < 60,
                "Timed out waiting for previews"
            );
            std::thread::sleep(std::time::Duration::from_millis(15));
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
    let cache = tempfile::tempdir()?;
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
        {
            let temp = tempfile::tempdir()?;
            let mut welcome = Studio::new(
                &Context::default(),
                temp.path().join("welcome"),
                Instant::now(),
            )?;
            welcome.welcome_fixture();
            render(&mut welcome, size)?.save(dir.join(format!("welcome{suffix}.png")))?;
            let mut starter = Studio::new(
                &Context::default(),
                temp.path().join("recommended"),
                Instant::now(),
            )?;
            starter.starter_fixture();
            render(&mut starter, size)?.save(dir.join(format!("recommended{suffix}.png")))?;
            let mut var = Studio::new(
                &Context::default(),
                temp.path().join("variations"),
                Instant::now(),
            )?;
            var.s.page = Page::Create;
            var.s.gen_settings.prompt = "A garden under a starry sky".into();
            var.start_variations(Some(2..8));
            render(&mut var, size)?.save(dir.join(format!("variations{suffix}.png")))?;
            let mut offer = Studio::new(
                &Context::default(),
                temp.path().join("offer"),
                Instant::now(),
            )?;
            offer.s.page = Page::Create;
            offer.s.welcome_seen = true;
            offer.s.view.reduced = true;
            offer.benchmark.test_parallelism(4);
            offer.s.workers.renderer = offer.root.join("sd-cli");
            offer.s.gen_settings.model = offer.root.join("Sunroom.safetensors");
            fs::write(&offer.s.workers.renderer, "fixture")?;
            fs::write(&offer.s.gen_settings.model, "fixture")?;
            render_when(&mut offer, size, |app| app.s.speed_offer_seen)?
                .save(dir.join(format!("speed-offer{suffix}.png")))?;
            ensure!(offer.s.speed_offer_seen && !offer.benchmark.busy());

            let mut filters = Studio::new(
                &Context::default(),
                temp.path().join("filters"),
                Instant::now(),
            )?;
            filters.s.page = Page::Discover;
            filters.s.discovery.automatic = false;
            filters.s.discovery.previews = false;
            filters.query = "dragon #ink @rita -#sketch".into();
            filters.browser.due = Some(0.);
            for (n, name) in ["Ink Dragon", "Cloud Dragon", "Jade Dragon"]
                .iter()
                .enumerate()
            {
                let mut model = catalog::Model::default();
                model.kind = Kind::Lora;
                model.source = catalog::SOURCES[n].into();
                model.name = name.to_string();
                model.family = "SDXL".into();
                model.creator = "rita".into();
                model.tags = vec!["ink".into()];
                model.url = format!("https://civitai.com/models/{}", n + 1);
                filters.models.push(model);
            }
            render(&mut filters, size)?.save(dir.join(format!("filters{suffix}.png")))?;
            let mut app = create_fixture(temp.path().into())?;
            let mut adapter = catalog::Model::default();
            adapter.kind = Kind::Lora;
            adapter.name = "Watercolor".into();
            adapter.family = "SD 1.5".into();
            adapter.path = Some("watercolor.safetensors".into());
            app.models.push(adapter.clone());
            app.use_model(&adapter);
            app.note.clear();
            app.s.gen_settings.prompt = "Morning light on a coast, soft shadows with atmospheric haze and delicate wildflowers. ".repeat(32);
            app.s.gen_settings.negative = "blur, watermark, artifacts, low resolution, ".repeat(32);
            render(&mut app, size)?.save(dir.join(format!("create-long{suffix}.png")))?;
            let mut app = Studio::new(
                &Context::default(),
                temp.path().join("review"),
                Instant::now(),
            )?;
            review_fixture(&mut app)?;
            render(&mut app, size)?.save(dir.join(format!("review{suffix}.png")))?;
            ensure!(app.s.training.checkpoint.as_ref() == Some(&app.s.gen_settings.model));
        }
        if online {
            let ctx = Context::default();
            let mut app = Studio::new(&ctx, cache.path().to_owned(), Instant::now())?;
            if suffix.is_empty() {
                app.start_discovery();
            }
            let screen = render(&mut app, size)?;
            ensure!(!app.models.is_empty(), "No provider returned listings");
            eprintln!("{} model listings", app.models.len());
            screen.save(dir.join(format!("catalog{suffix}.png")))?;
            app.save_state();
            drop(app);
            let mut details =
                Studio::new(&Context::default(), cache.path().to_owned(), Instant::now())?;
            details.right = true;
            render(&mut details, size)?.save(dir.join(format!("details{suffix}.png")))?;
        }
    }
    Ok(())
}

fn create_fixture(root: PathBuf) -> Result<Studio> {
    let mut app = Studio::new(&Context::default(), root, Instant::now())?;
    app.s.page = Page::Create;
    app.s.speed_offer_seen = true;
    app.s.workers.renderer = app.root.join("sd-cli");
    fs::write(&app.s.workers.renderer, "fixture")?;
    let mut base = catalog::Model::default();
    base.kind = Kind::Checkpoint;
    base.family = "SDXL".into();
    base.name = "Sunroom".into();
    base.path = Some(app.root.join("Sunroom.safetensors"));
    app.s.gen_settings.model = base.path.clone().unwrap();
    fs::write(&app.s.gen_settings.model, "fixture")?;
    app.models.push(base);
    Ok(app)
}

#[test]
#[ignore = "write ADetailer layout PNGs to BOP_SCREEN_DIR"]
fn capture_adetailer() -> Result<()> {
    use Action::{Click, Scroll};
    let dir = std::env::var_os("BOP_SCREEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("bop-screens"));
    fs::create_dir_all(&dir)?;
    for (suffix, size) in [("", vec2(1360., 850.)), ("-compact", vec2(900., 620.))] {
        for (section, actions) in [
            ("detail", vec![Click("ADetailer"), Scroll(165.)]),
            (
                "inpaint",
                vec![
                    Click("ADetailer"),
                    Scroll(245.),
                    Click("Inpaint parameters"),
                    Scroll(375.),
                ],
            ),
        ] {
            let temp = tempfile::tempdir()?;
            let mut app = create_fixture(temp.path().into())?;
            app.s.gen_settings.prompt = "A portrait in watercolor, sunlit garden".into();
            let e = &mut app.s.gen_settings.effects;
            e.detail = true;
            e.passes[0].detector = Some("yolov8n-seg.onnx".into());
            e.passes[0].prompt = "Soft daylight, delicate brushwork".into();
            e.passes[0].use_steps = true;
            e.passes[1].enabled = true;
            e.passes[1].detector = Some("face_yolov8n.safetensors".into());
            render_after(&mut app, size, |_| true, &actions)?
                .save(dir.join(format!("{section}{suffix}.png")))?;
        }
    }
    Ok(())
}

// Exercise the controls that only appear with a project and saved comparisons.
// Use temporary synthetic fixtures so no user images are read during capture.
fn review_fixture(app: &mut Studio) -> Result<()> {
    use bop_not_slop::{
        runtime::{Job, Status, Task},
        training,
    };
    app.s.page = Page::Train;
    let mut checkpoint = catalog::Model::default();
    checkpoint.kind = Kind::Checkpoint;
    checkpoint.name = "Garden lights XL".into();
    checkpoint.family = "SDXL 1.0".into();
    checkpoint.path = Some("garden-lights-xl.safetensors".into());
    app.s.gen_settings.model = checkpoint.path.clone().unwrap();
    app.models.push(checkpoint);
    let t = &mut app.s.training;
    t.folder = app.root.join("Color studies");
    t.buckets = true;
    t.captions = true;
    t.sample_checkpoints = true;
    t.sample_model = Some(app.s.gen_settings.model.clone());
    fs::create_dir(&t.folder)?;
    for (i, (width, height)) in [(192, 128), (128, 192), (160, 160)].into_iter().enumerate() {
        let path = t.folder.join(format!("Study {}.png", i + 1));
        image::RgbImage::from_fn(width, height, |x, y| {
            let tone = (i * 63) as u8;
            image::Rgb([
                tone + (x / 2) as u8,
                50 + (y / 2) as u8,
                230 - ((x + y) / 3) as u8,
            ])
        })
        .save(&path)?;
        if i == 0 {
            fs::write(path.with_extension("txt"), "gradient, blue")?;
        }
    }
    let data = training::inspect(&t.folder)?;
    app.review = Some(training::review::inspect(&data, t));
    let mut run = Job::new(Task::Train(Box::new(t.clone())), &[]);
    run.status = Status::Done;
    let id = run.id;
    app.s.jobs.push(run);
    let settings = t.clone();
    fs::write(app.root.join("style-sdxl-step10.safetensors"), [])?;
    let output = app.root.join("style-sdxl.safetensors");
    ensure!(app.schedule_samples(id, &settings, &output) == data.samples.len());
    for (job, sample) in app.s.jobs.iter_mut().skip(1).zip(&data.samples) {
        job.status = Status::Done;
        job.output = Some(sample.path.clone());
    }
    app.data = Some(data);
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
    for (pass, mode) in ["grid", "map", "list"].into_iter().enumerate() {
        app.s.discovery.grid = mode == "grid";
        app.s.view.list = mode == "list";
        let mut frames = Vec::with_capacity(100);
        for i in 0..105 {
            let start = Instant::now();
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1360., 850.))),
                time: Some((i + 105 * pass) as f64 / 60.),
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
            "Studio setup {:?}, 10k Discover view={mode}, 100 frames p50 {:?}, p95 {:?}",
            startup, frames[49], frames[94]
        );
    }
    Ok(())
}
