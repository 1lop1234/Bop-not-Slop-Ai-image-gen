//! Exercise the real search field and clickable chips with an egui clock.
//! Default tests disable providers or intercept requests before transport.
use super::*;
use anyhow::Result;
use std::{collections::HashMap, time::Instant};

fn offline(page: Page) -> Result<(tempfile::TempDir, Studio)> {
    let dir = tempfile::tempdir()?;
    let mut app = Studio::new(&Context::default(), dir.path().into(), Instant::now())?;
    app.s.page = page;
    app.s.discovery.enabled = [false; 4];
    app.s.discovery.previews = false;
    app.ctx.style_mut(|s| s.animation_time = 0.);
    frame(&mut app, 0., vec![]);
    frame(&mut app, 0.01, key(Key::Slash));
    Ok((dir, app))
}

fn key(key: Key) -> Vec<Event> {
    [true, false]
        .into_iter()
        .map(|pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        })
        .collect()
}

fn frame(app: &mut Studio, time: f64, events: Vec<Event>) -> HashMap<String, Pos2> {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1360., 850.))),
        time: Some(time),
        events,
        ..Default::default()
    };
    let output = app.ctx.clone().run(input, |ctx| app.discover(ctx));
    if !app.browser.intercept_requests {
        assert_eq!(app.pending, 0);
    }
    output
        .shapes
        .into_iter()
        .filter_map(|shape| match shape.shape {
            Shape::Text(t) => Some((t.galley.text().to_owned(), t.pos + t.galley.size() * 0.5)),
            _ => None,
        })
        .collect()
}

#[test]
fn enter_moves_filters_below_search_and_click_removes_only_one_chip() -> Result<()> {
    for page in [Page::Discover, Page::Library] {
        let (_dir, mut app) = offline(page)?;
        let input = "dragon #ink @rita -#sketch";
        frame(&mut app, 0.1, vec![Event::Paste(input.into())]);
        assert_eq!(app.query, input);
        assert!(app.browser.due.is_some());
        frame(&mut app, 0.2, key(Key::Enter));
        assert!(
            app.browser.due.is_none(),
            "Enter must cancel the idle submit"
        );
        assert_eq!(app.query, "dragon");
        assert_eq!(app.browser.refine.included, ["ink"]);
        assert_eq!(app.browser.refine.excluded, ["sketch"]);
        assert_eq!(app.browser.refine.creator, "rita");
        let labels = frame(&mut app, 0.3, vec![]);
        let pos = labels["#ink"];
        assert!(pos.y > labels["dragon"].y);
        assert!(labels["@rita"].y > labels["dragon"].y);
        for (time, pressed) in [(0.4, true), (0.5, false)] {
            frame(
                &mut app,
                time,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert!(app.browser.refine.included.is_empty());
        assert_eq!(app.browser.refine.excluded, ["sketch"]);
        assert_eq!(app.browser.refine.creator, "rita");
        assert_eq!(app.query, "dragon");
        if page == Page::Library {
            assert_eq!(app.serial, 0);
        }
    }
    Ok(())
}

#[test]
fn last_edit_restarts_the_idle_timer_and_a_tag_only_query_clears() -> Result<()> {
    let (_dir, mut app) = offline(Page::Discover)?;
    frame(&mut app, 0.1, vec![Event::Text("#dra".into())]);
    frame(&mut app, 0.9, vec![Event::Text("gon".into())]);
    frame(&mut app, 1.2, vec![]);
    assert_eq!(app.query, "#dragon");
    assert!(app.browser.refine.included.is_empty());
    frame(&mut app, 1.95, vec![]);
    assert!(app.query.is_empty());
    assert_eq!(app.browser.refine.included, ["dragon"]);
    let labels = frame(&mut app, 3., vec![]);
    assert!(labels.contains_key("#dragon"));
    // Converting a token on pause must not steal focus from a user still typing.
    frame(&mut app, 3.1, vec![Event::Text("castle".into())]);
    assert_eq!(app.query, "castle");
    assert_eq!(app.browser.refine.included, ["dragon"]);
    Ok(())
}

#[test]
fn only_one_dispatch_per_pause_enter_or_provider_change() -> Result<()> {
    let (_dir, mut app) = offline(Page::Discover)?;
    app.browser.intercept_requests = true;
    app.s.discovery.enabled = [true, false, true, false];
    frame(&mut app, 0.1, vec![Event::Text("dra".into())]);
    frame(&mut app, 0.85, vec![Event::Text("gon".into())]);
    let waiting = frame(&mut app, 1.2, vec![]);
    assert!(!waiting.contains_key("No matches"));
    assert!(app.waiting_for_search());
    assert_eq!(app.serial, 0);
    let fetching = frame(&mut app, 1.86, vec![]);
    assert!(fetching.contains_key("Searching platforms…"));
    assert_eq!(app.browser.loading, [true, false, true, false]);
    assert_eq!(app.pending, 2);
    assert_eq!(app.browser.filter.as_ref().unwrap().0, "dragon");
    let serial = app.serial;
    frame(&mut app, 1.90, key(Key::Enter));
    assert_eq!(app.serial, serial);
    assert_eq!(app.pending, 2);
    assert!(app.browser.due.is_none());
    app.receive_catalog(serial, 0, Ok(Vec::new()));
    assert!(!frame(&mut app, 2., vec![]).contains_key("No matches"));
    app.receive_catalog(serial, 2, Ok(Vec::new()));
    assert!(frame(&mut app, 2.1, vec![]).contains_key("No matches"));
    app.commit_search(true);
    assert_eq!(app.pending, 0, "identical recent results should be reused");
    app.s.discovery.enabled[1] = true;
    app.commit_search(true);
    assert_eq!(app.browser.loading, [false, true, false, false]);
    app.query = "castle #dragon".into();
    app.defer_search();
    app.commit_search(true);
    assert_eq!(app.query, "castle");
    assert_eq!(app.browser.filter.as_ref().unwrap().3.tags, ["dragon"]);
    assert!(app.browser.due.is_none());
    assert!(app.serial > serial);
    app.receive_catalog(serial, 1, Ok(Vec::new()));
    assert_eq!(
        app.pending, 3,
        "stale replies must not consume newer requests"
    );
    frame(&mut app, 4., vec![]);
    assert_eq!(app.pending, 3);
    Ok(())
}

#[test]
fn local_modes_clear_and_opt_out_do_not_send_queries() -> Result<()> {
    let (_dir, mut app) = offline(Page::Discover)?;
    app.browser.intercept_requests = true;
    app.s.discovery.enabled = [true; 4];
    app.query = "dragon".into();
    app.defer_search();
    app.query.clear();
    app.defer_search();
    frame(&mut app, 1.2, vec![]);
    assert_eq!(app.serial, 0);
    app.s.discovery.idle_search = Some(false);
    frame(&mut app, 1.5, vec![Event::Text("castle #sky".into())]);
    frame(&mut app, 2.6, vec![]);
    assert_eq!(app.query, "castle");
    assert_eq!(app.browser.refine.included, ["sky"]);
    assert_eq!(app.serial, 0);
    app.s.discovery.idle_search = Some(true);
    app.browser.order = Order::Cached;
    app.commit_search(true);
    app.browser.order = Order::Popular;
    app.saved = true;
    app.commit_search(true);
    app.saved = false;
    app.browser.refine.availability = filters::Availability::Installed;
    app.commit_search(true);
    app.browser.refine.availability = filters::Availability::Any;
    app.s.page = Page::Library;
    app.commit_search(true);
    assert_eq!(app.serial, 0);
    app.s.page = Page::Discover;
    app.browser.source = Some(1);
    app.s.discovery.idle_search = Some(false);
    frame(&mut app, 2.7, key(Key::Enter));
    assert_eq!(app.browser.loading, [false, true, false, false]);
    Ok(())
}

#[test]
#[ignore = "Live public dragon search on enabled platforms without installing any files"]
fn live_dragon_search() -> Result<()> {
    let (_dir, mut app) = offline(Page::Discover)?;
    app.s.discovery.enabled = [true; 4];
    app.query = "dragon".into();
    app.defer_search();
    let ctx = app.ctx.clone();
    let _ = ctx.run(
        RawInput {
            time: Some(2.),
            ..Default::default()
        },
        |ctx| app.discover(ctx),
    );
    assert_eq!(app.pending, 4);
    let start = Instant::now();
    while app.pending > 0 {
        anyhow::ensure!(
            start.elapsed().as_secs() < 60,
            "Timed out waiting for Discover"
        );
        std::thread::sleep(std::time::Duration::from_millis(60));
        let _ = ctx.run(Default::default(), |ctx| app.draw(ctx));
    }
    eprintln!(
        "{} visible results. Provider errors: {:?}",
        app.visible().len(),
        app.browser.errors
    );
    assert!(!app.visible().is_empty());
    Ok(())
}
