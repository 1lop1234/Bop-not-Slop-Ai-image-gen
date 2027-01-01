//! Supervise local inference and training without opening a shell.
use crate::{
    catalog::{self, Model},
    generation::{self, Generation},
    training::{self, Training},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub fn stamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn atomic_bytes(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest.parent().context("No output directory")?;
    let mut f = tempfile::NamedTempFile::new_in(parent)?;
    f.write_all(bytes)?;
    f.as_file().sync_all()?;
    f.persist(dest)?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Task {
    Generate(Box<Generation>, Option<u64>),
    Train(Box<Training>),
    Download(Box<Model>),
    AutoRenderer,
    AutoTrainer,
    Renderer(String),
    Trainer(bool),
    TrainingBase,
    Tagger,
    Vision,
    Weight(String),
}

impl Task {
    pub fn title(&self) -> String {
        match self {
            Self::Generate(g, _) => format!(
                "{}  /  {}",
                if g.init.is_some() {
                    "Refine"
                } else {
                    "Generate"
                },
                g.prompt.chars().take(40).collect::<String>()
            ),
            Self::Train(t) => match t.checkpoint.as_ref().and_then(|p| p.file_name()) {
                Some(name) => format!("Train  /  {}  ·  {}", t.trigger, name.to_string_lossy()),
                None => format!("Train  /  {}", t.trigger),
            },
            Self::Download(m) => format!("Install  /  {}", m.name),
            Self::Weight(name) => format!("Get  /  {name}"),
            Self::AutoRenderer => "First setup  /  Renderer".into(),
            Self::AutoTrainer => "Setup  /  LoRA trainer".into(),
            Self::Renderer(name) => format!("Set up  /  {name}"),
            Self::TrainingBase => "Download SD 1.5 training base".into(),
            Self::Vision => "Install  /  SmolVLM".into(),
            Self::Tagger => "Install  /  Local captioner".into(),
            Self::Trainer(cuda) => format!("Set up  /  Plakat{}", if *cuda { " CUDA" } else { "" }),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Status {
    Waiting,
    Running,
    Interrupted,
    Failed,
    Cancelled,
    Done,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: u64,
    #[serde(default)]
    pub variation_group: Option<u64>,
    #[serde(default)]
    pub model_directory: Option<PathBuf>,
    pub task: Task,
    pub status: Status,
    pub note: String,
    pub millis: u64,
    pub output: Option<PathBuf>,
}
impl Job {
    pub fn new(task: Task, jobs: &[Job]) -> Self {
        Self {
            id: stamp().max(jobs.last().map_or(1, |j| j.id.saturating_add(1))),
            task,
            variation_group: None,
            model_directory: None,
            status: Status::Waiting,
            note: String::new(),
            millis: 0,
            output: None,
        }
    }
}

pub fn recover(jobs: &mut [Job]) {
    for j in jobs {
        if matches!(j.status, Status::Running | Status::Waiting) {
            j.status = Status::Interrupted;
            j.note = "The app closed before completion. Retry when ready.".into();
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Workers {
    pub renderer: PathBuf,
    pub trainer: PathBuf,
}

pub struct Completion {
    pub output: PathBuf,
    pub models: Vec<Model>,
}
pub enum Event {
    Saving,
    BaseCopy(u64, u64),
    Progress(u64, u64, Option<Duration>),
    Finished(Result<Completion>, u64),
}

/// Start the clock at the first completed step. Loading weights and resuming
/// an earlier checkpoint should not be counted as optimizer work.
#[derive(Default)]
struct StepClock {
    first: Option<(u64, u64, Instant)>,
}

impl StepClock {
    fn remaining(&mut self, done: u64, total: u64, now: Instant) -> Option<Duration> {
        if done == 0 || done >= total {
            self.first = None;
            return None;
        }
        let (start, goal, at) = *self.first.get_or_insert((done, total, now));
        if goal != total || done < start {
            self.first = Some((done, total, now));
            return None;
        }
        if done == start {
            return None;
        }
        let per_step = now.duration_since(at).as_secs_f64() / (done - start) as f64;
        Duration::try_from_secs_f64(per_step * (total - done) as f64).ok()
    }
}

pub struct Active {
    pub id: u64,
    pub rx: mpsc::Receiver<Event>,
    pub cancel: Arc<AtomicBool>,
    pub progress: (u64, u64),
    pub remaining: Option<Duration>,
    pub saving: bool,
    pub copying_base: bool,
    pub start: Instant,
}

impl Drop for Active {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Active {
    pub fn start(
        job: &Job,
        root: PathBuf,
        workers: Workers,
        token: Option<String>,
        wake: impl Fn() + Send + 'static,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let id = job.id;
        let task = job.task.clone();
        let location = (
            id,
            job.model_directory
                .clone()
                .unwrap_or_else(|| root.join("models")),
        );
        let start = Instant::now();
        thread::spawn(move || {
            let mut last = None;
            let rendering = matches!(task, Task::Generate(..));
            let mut clock =
                matches!(task, Task::Train(_) | Task::Generate(..)).then(StepClock::default);
            let report = |done, total, copying: bool| {
                if done == total
                    || done == 0
                    || last.is_none_or(|t: Instant| t.elapsed() >= Duration::from_millis(75))
                {
                    let now = Instant::now();
                    let event = if rendering && total == 0 {
                        Event::Saving
                    } else if copying {
                        Event::BaseCopy(done, total)
                    } else {
                        let remaining = clock.as_mut().and_then(|c| c.remaining(done, total, now));
                        Event::Progress(done, total, remaining)
                    };
                    let _ = tx.send(event);
                    last = Some(now);
                    wake();
                }
            };
            let result = execute(
                task,
                &root,
                location,
                workers,
                token.as_deref(),
                &flag,
                report,
            );
            let _ = tx.send(Event::Finished(result, start.elapsed().as_millis() as u64));
            wake();
        });
        Self {
            id,
            rx,
            cancel,
            progress: (0, 0),
            saving: false,
            copying_base: false,
            remaining: None,
            start,
        }
    }
}

/// Generate a saved image or a temporary preview through the same validated path.
pub fn render(
    g: &Generation,
    renderer: &Path,
    engines: &Path,
    output: &Path,
    cancel: &AtomicBool,
    report: &mut impl FnMut(u64, u64),
) -> Result<()> {
    // Resolve at execution, including retries, Live Canvas and benchmarks.
    // Keep automatic slots out of editable settings and other checkpoints.
    let ready = generation::anima::resolve(g, engines.parent().unwrap_or(engines), cancel)?;
    generation::render(&ready, renderer, engines, output, cancel, report)
}

fn execute(
    task: Task,
    root: &Path,
    (id, models): (u64, PathBuf),
    workers: Workers,
    token: Option<&str>,
    cancel: &AtomicBool,
    mut send: impl FnMut(u64, u64, bool),
) -> Result<Completion> {
    let mut report = |done, total| send(done, total, false);
    let runs = root.join("runs");
    let engines = root.join("engines");
    for p in [&runs, &engines, &models] {
        fs::create_dir_all(p)?;
    }
    let mut added = vec![];
    let output = match task {
        Task::Download(m) => {
            let installed = catalog::install(&m, &models, token, cancel, report)?;
            let path = installed
                .path
                .clone()
                .context("No file after installation")?;
            added.push(installed);
            path
        }
        Task::Weight(name) => {
            let starter = generation::starter_weights()
                .into_iter()
                .chain(generation::lcm_weights())
                .chain(generation::anima_weights())
                .chain([
                    generation::esrgan_weight(),
                    generation::canny_weight(),
                    generation::character_weight(),
                ])
                .find(|w| w.name == name)
                .context("Unknown weight preset")?;
            let path = generation::install_weight(&starter, &models, cancel, report)?;
            if name.starts_with("SDXS") {
                added = catalog::scan(&path)?;
                for m in &mut added {
                    m.name = starter.name.clone();
                    m.family = "SDXS".into();
                    m.kind = catalog::Kind::Checkpoint;
                    m.license = starter.license.clone();
                    m.url = starter.source.clone();
                }
            }
            path
        }
        Task::AutoRenderer => crate::bootstrap::install_renderer(&engines, cancel, report)?,
        Task::AutoTrainer => training::install_engine(&engines, cancel, report)?,
        Task::Renderer(name) => {
            let engine = generation::engines()
                .into_iter()
                .find(|e| e.name == name)
                .context("Unknown engine")?;
            generation::install_engine(&engine, &engines, cancel, report)?
        }
        Task::Tagger => crate::tagger::install(root, cancel, report)?,
        Task::Vision => crate::vision::install(root, cancel, report)?,
        Task::TrainingBase => {
            training::cache::install(&root.join("training-base"), cancel, report)?
        }
        Task::Trainer(cuda) => {
            if cuda {
                training::install_cuda_engine(&engines, cancel, report)?
            } else {
                training::install_engine(&engines, cancel, report)?
            }
        }
        Task::Generate(g, _) => {
            let path = runs.join(format!("{id}.png"));
            render(&g, &workers.renderer, &engines, &path, cancel, &mut report)?;
            path
        }
        Task::Train(t) => {
            generation::persistent::release();
            let dir = runs.join(id.to_string());
            fs::create_dir_all(&dir)?;
            let mut prepared = training::prepare_with_progress(
                &t,
                &workers.trainer,
                &dir,
                cancel,
                &mut |done, total| send(done, total, true),
            )?;
            send(0, 0, false);
            let mut report = |done, total| send(done, total, false);
            prepared.command.current_dir(&dir);
            let cache = root.join("training-base");
            if t.checkpoint.is_none() && t.base == "sd15" && training::cache::ready(&cache) {
                prepared.command.env("PLAKAT_CACHE_DIR", &cache);
            }
            run(
                &mut prepared.command,
                cancel,
                training::progress,
                &mut report,
            )?;
            training::verify(&prepared.output)?;
            added = catalog::scan(&prepared.output)?;
            for m in &mut added {
                m.name = format!("{} / {}", t.trigger, id);
                m.triggers = vec![t.trigger.clone()];
                m.family = match t.base.as_str() {
                    "sdxl" => "SDXL 1.0",
                    "sd15" => "SD 1.5",
                    "sd21" => "SD 2.1",
                    _ => &t.base,
                }
                .into();
                m.kind = catalog::Kind::Lora;
            }
            prepared.output.clone()
        }
    };
    Ok(Completion {
        output,
        models: added,
    })
}

// The GUI owns a single compute slot. Bound both log memory and the frequency of UI changes.
fn reader(mut input: impl Read + Send + 'static, tx: mpsc::SyncSender<String>) {
    thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut line = Vec::with_capacity(256);
        while let Ok(n) = input.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &c in &buf[..n] {
                if c == b'\r' || c == b'\n' || line.len() >= 4096 {
                    if !line.is_empty() {
                        if tx
                            .send(String::from_utf8_lossy(&line).into_owned())
                            .is_err()
                        {
                            return;
                        }
                        line.clear();
                    }
                } else {
                    line.push(c);
                }
            }
        }
        if !line.is_empty() {
            let _ = tx.send(String::from_utf8_lossy(&line).into_owned());
        }
    });
}

pub fn hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

// sd.cpp reports the actual failing tensor before model_runtime.cpp
// emits its generic failure. Keep one actionable line and one bounded detail.
fn model_error(line: &str, lower: &str) -> Option<String> {
    let message = lower.trim_start().strip_prefix("[e] ")?;
    if message.starts_with("model metadata validation failed") {
        return Some(
            "The engine couldn't load the model. Check the base and any Separate weights.".into(),
        );
    }
    let shape = message.contains("wrong shape in model metadata")
        || message.contains("incompatible tensor part")
        || message.contains("invalid tensor part");
    if !shape
        && !message.contains("not in model metadata")
        && !message.contains("missing from model metadata")
    {
        return None;
    }
    let help = if message.contains("text_encoders.llm.") {
        "Check the text encoder in Create → Separate weights → LLM."
    } else if message.starts_with("conditioner ") {
        "Check the text encoder for this model in Create → Separate weights."
    } else if message.starts_with("vae ") || message.contains("first_stage_model.") {
        "Check the VAE for this model in Create → Separate weights."
    } else {
        "Check the selected base model and its required files."
    };
    let reason = if shape {
        "Model dimensions don't match."
    } else {
        "A required model part is missing."
    };
    let detail: String = line
        .trim()
        .split(" --- ")
        .next()?
        .chars()
        .take(320)
        .collect();
    Some(format!("{reason} {help}\n{detail}"))
}

pub fn run(
    cmd: &mut Command,
    cancel: &AtomicBool,
    progress: fn(&str) -> Option<(u32, u32)>,
    report: &mut impl FnMut(u64, u64),
) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    let mut child = hidden(cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context(
            "Could not start the selected engine. Check its path and dependencies in Setup.",
        )?;
    let (tx, rx) = mpsc::sync_channel(128);
    reader(child.stdout.take().unwrap(), tx.clone());
    reader(child.stderr.take().unwrap(), tx);
    let mut error = String::new();
    let mut last = String::new();
    let mut model_issue = None;
    let mut out_of_memory = false;
    let mut exit = None;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cancelled");
        }
        if exit.is_none() {
            exit = child.try_wait()?;
        }
        match rx.recv_timeout(Duration::from_millis(45)) {
            Ok(line) => {
                if let Some((n, total)) = progress(&line) {
                    report(n as u64, total as u64);
                }
                let s = line.to_ascii_lowercase();
                if s.contains("out of memory")
                    || s.contains("alloc failed")
                    || s.contains("cuda_error_out_of_memory")
                {
                    out_of_memory = true;
                } else {
                    if model_issue.is_none() {
                        model_issue = model_error(&line, &s);
                    }
                    if error.is_empty()
                        && (s.trim_start().starts_with("[e] ")
                            || s.contains("error")
                            || s.contains("failed"))
                    {
                        error = line.chars().take(320).collect();
                    }
                }
                last = line.chars().take(320).collect();
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if exit.is_some() {
                    break;
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(mpsc::RecvTimeoutError::Timeout) if exit.is_some() => break,
            Err(_) => (),
        }
    }
    let status = exit.context("Engine did not report an exit status")?;
    if !status.success() {
        if out_of_memory {
            bail!(
                "Out of memory. Try a smaller size, enable memory saving, or reduce training rank."
            );
        }
        if let Some(issue) = model_issue {
            bail!("{issue}");
        }
        bail!(
            "Engine stopped ({status}). {}",
            if error.is_empty() { last } else { error }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_diagnostics_name_the_failing_component() {
        for (line, expected) in [
            (
                "[E] VAE tensor 'first_stage_model.decoder.conv_in.weight' not in model metadata",
                "VAE",
            ),
            (
                "[E] Conditioner model tensor 'text_encoders.llm.model.norm.weight' not in model metadata",
                "LLM",
            ),
            (
                "[E] Diffusion model tensor 'a' has wrong shape in model metadata: got [1], expected [2]",
                "dimensions",
            ),
        ] {
            let note = model_error(line, &line.to_ascii_lowercase()).unwrap();
            assert!(note.lines().next().unwrap().contains(expected));
            assert!(note.ends_with(line));
        }
        assert!(model_error("[I] ok", "[i] ok").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn first_tensor_error_survives_the_engine_summary_and_oom_has_priority() {
        for (extra, expected) in [("", "VAE"), ("out of memory", "Out of memory")] {
            let error = run(
                Command::new("sh").args(["-c", "echo \"[E] VAE tensor 'first_stage_model.decoder' not in model metadata --- residency.cpp:910\"; echo '[E] model metadata validation failed --- model_runtime.cpp:504'; echo \"$1\"; exit 1", "fixture", extra]),
                &AtomicBool::new(false), |_| None, &mut |_, _| {}
            ).unwrap_err().to_string();
            assert!(
                error.contains(expected) && !error.contains("model_runtime"),
                "{error}"
            );
        }
    }

    #[test]
    fn training_estimates_skip_startup_and_previously_completed_steps() {
        let mut clock = StepClock::default();
        let at = Instant::now();
        assert_eq!(clock.remaining(0, 70, at), None);
        assert_eq!(clock.remaining(51, 70, at + Duration::from_secs(60)), None);
        assert_eq!(
            clock.remaining(53, 70, at + Duration::from_secs(66)),
            Some(Duration::from_secs(51))
        );
        assert_eq!(clock.remaining(54, 80, at + Duration::from_secs(69)), None);
        assert_eq!(clock.remaining(80, 80, at + Duration::from_secs(120)), None);
    }
    #[test]
    fn recovery_is_explicit() {
        let mut jobs = vec![Job::new(Task::Trainer(false), &[])];
        jobs.push(Job::new(Task::Trainer(false), &jobs));
        jobs[0].status = Status::Running;
        assert!(jobs[0].id < jobs[1].id);
        recover(&mut jobs);
        assert!(jobs.iter().all(|j| j.status == Status::Interrupted));
    }
    #[test]
    fn settings_replace_safely() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("preferences.json");
        atomic_bytes(&p, b"one").unwrap();
        atomic_bytes(&p, b"two").unwrap();
        assert_eq!(fs::read(p).unwrap(), b"two");
    }
    #[cfg(unix)]
    #[test]
    fn processes_and_cancellation() {
        let cancel = AtomicBool::new(false);
        let mut n = 0;
        run(
            Command::new("printf").arg("abc\rdef"),
            &cancel,
            |_| Some((1, 2)),
            &mut |_, _| n += 1,
        )
        .unwrap();
        assert_eq!(n, 2);
        let flag = Arc::new(cancel);
        let f = flag.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            f.store(true, Ordering::Relaxed);
        });
        let start = Instant::now();
        assert!(
            run(
                Command::new("sleep").arg("5"),
                &flag,
                |_| None,
                &mut |_, _| {}
            )
            .is_err()
        );
        assert!(start.elapsed().as_secs() < 2);
    }
}
