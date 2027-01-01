//! Warm text-to-image worker for the pinned native engine. A crash, stale
//! model, or unsupported setting never changes the existing CLI contract.
//! Each worker owns one context, no listening port, and no output file access.
mod native;
#[cfg(test)]
mod tests;

use super::{Generation, Prepared, RELEASE, StepPreviews, preview::MAX_EDGE};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Mutex, Once,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

const SWITCH: &str = "--bno-render-worker";
const IDLE: Duration = Duration::from_secs(90);
const MAX_REQUEST: usize = 1024 * 1024;
static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

// SHA-256 of sorted file names (NUL-terminated) and raw SHA-256 digests,
// including resolved .so aliases and all ggml plugins, from the verified
// master-1352-400a530 archives. New releases must review the C ABI again.
fn check_libraries(dir: &Path) -> Result<()> {
    let accepted = if cfg!(target_os = "linux") {
        [
            "7e65ae91eeeabe9730ae84044a667c3d71b4544ef9e8883f016ed45ff5211641",
            "6fe40c5260eccf9dc8f2aee003a60fb0af548db8b5b925c246f6f40185157199",
        ]
    } else if cfg!(windows) {
        [
            "5971ac61091dc3f71975b31be2495a7bc4fd97e9e011f091a2f0c2437b3d706f",
            "a343369c25ad590ff886d36ca7ef66bde957501095355bd0bfc8bad80681cb6b",
        ]
    } else {
        anyhow::bail!("No verified native library for this target")
    };
    let mut paths = vec![];
    let mut size = 0_u64;
    for item in fs::read_dir(dir)? {
        let item = item?;
        let name = item
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("Unexpected filename"))?;
        let lower = name.to_ascii_lowercase();
        if lower.contains(".so") || lower.contains(".dll") {
            ensure!(item.file_type()?.is_file(), "Unexpected library alias");
            size = size.saturating_add(item.metadata()?.len());
            ensure!(
                size < 240_000_000 && paths.len() < 128,
                "Unsupported engine"
            );
            paths.push(name);
        }
    }
    paths.sort_unstable();
    let mut hash = Sha256::new();
    for name in paths {
        let mut file = Sha256::new();
        io::copy(&mut fs::File::open(dir.join(&name))?, &mut file)?;
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update(file.finalize());
    }
    ensure!(
        accepted.contains(&format!("{:x}", hash.finalize()).as_str()),
        "Unsupported native engine"
    );
    Ok(())
}

#[derive(Debug, PartialEq)]
struct Identity {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    created: Option<SystemTime>,
    #[cfg(unix)]
    inode: (u64, u64),
}

impl Identity {
    fn read(path: &Path) -> Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let path = path.canonicalize()?;
        let meta = fs::metadata(&path)?;
        Ok(Self {
            path,
            size: meta.len(),
            modified: meta.modified()?,
            created: meta.created().ok(),
            #[cfg(unix)]
            // Hard-linking staged adapters changes ctime without changing data.
            inode: (meta.dev(), meta.ino()),
        })
    }
}

#[derive(Debug, PartialEq)]
struct Key {
    engine: Identity,
    model: Identity,
    threads: u32,
    backend: String,
    adapters: Vec<(Identity, f32)>,
}

impl Key {
    fn new(g: &Generation, exe: &Path, engines: &Path) -> Result<Self> {
        ensure!(
            g.character.is_none()
                && !g.effects.hires
                && !g.effects.control
                && g.init.is_none()
                && g.mask.is_none()
                && !g.split_model
                && !g.low_memory
                && g.vram_gb == 0
                && g.vae.is_none()
                && g.clip_l.is_none()
                && g.clip_g.is_none()
                && g.t5xxl.is_none()
                && g.llm.is_none()
                && g.model.is_absolute()
                && cfg!(all(
                    any(target_os = "linux", windows),
                    target_arch = "x86_64"
                ))
                && std::env::var_os("BNO_DISABLE_WARM_RENDER").is_none(),
            "Requires CLI"
        );
        let engine = Identity::read(exe)?;
        let dir = engine.path.parent().context("Missing engine directory")?;
        ensure!(
            dir.parent() == Some(engines.canonicalize()?.as_path())
                && dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| name.starts_with(&format!("sd-{RELEASE}-")))
                && engine.path.file_name()
                    == Some(std::ffi::OsStr::new(if cfg!(windows) {
                        "sd-cli.exe"
                    } else {
                        "sd-cli"
                    })),
            "Use the configured CLI"
        );
        ensure!(
            !dir.join(if cfg!(windows) {
                "ggml-cuda.dll"
            } else {
                "libggml-cuda.so"
            })
            .exists(),
            "CUDA builds use the CLI"
        );
        let mut adapters = Vec::new();
        for l in &g.loras {
            if l.weight != 0.0 {
                ensure!(l.path.is_absolute(), "Relative adapter path");
                adapters.push((Identity::read(&l.path)?, l.weight));
            }
        }
        Ok(Self {
            engine,
            model: Identity::read(&g.model)?,
            threads: g.threads,
            backend: g.backend.clone(),
            adapters,
        })
    }
}

enum Reply {
    Step(u64, u64),
    Preview(image::RgbImage),
    Pixels(Vec<u8>),
}

fn replies(pipe: impl Read, tx: mpsc::SyncSender<Reply>) -> Result<()> {
    let mut pipe = BufReader::new(pipe);
    loop {
        let mut line = String::new();
        ensure!(
            (&mut pipe).take(120).read_line(&mut line)? > 0 && line.ends_with('\n'),
            "Invalid worker reply"
        );
        let parts: Vec<_> = line.split_whitespace().collect();
        let reply = match parts.as_slice() {
            ["step", n, t] => Reply::Step(n.parse()?, t.parse()?),
            ["preview", width, height] => {
                let (w, h): (u32, u32) = (width.parse()?, height.parse()?);
                ensure!(
                    (1..=MAX_EDGE).contains(&w) && (1..=MAX_EDGE).contains(&h),
                    "Invalid preview dimensions"
                );
                let mut frame = image::RgbImage::new(w, h);
                pipe.read_exact(frame.as_mut())?;
                Reply::Preview(frame)
            }
            ["rgb", len, sha] => {
                let len: usize = len.parse()?;
                ensure!((1..=4096 * 4096 * 3).contains(&len), "Invalid pixel count");
                let mut buf = vec![0; len];
                pipe.read_exact(&mut buf)?;
                ensure!(
                    format!("{:x}", Sha256::digest(&buf)) == *sha,
                    "Invalid frame"
                );
                Reply::Pixels(buf)
            }
            _ => anyhow::bail!("Unexpected output from render worker"),
        };
        tx.send(reply)
            .map_err(|_| anyhow::anyhow!("Worker disconnected"))?;
    }
}

struct Worker {
    key: Key,
    child: Child,
    _exe: tempfile::TempPath,
    rx: Receiver<Reply>,
    last: Instant,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn start(key: Key) -> Result<Self> {
        let dir = key
            .engine
            .path
            .parent()
            .context("Missing engine directory")?;
        // GGML scans the host executable's directory for plugins. Run a
        // private copy beside the verified libraries, never in Downloads.
        let mut exe = tempfile::Builder::new()
            .prefix(".bno-worker-")
            .suffix(std::env::consts::EXE_SUFFIX)
            .tempfile_in(dir)?;
        #[cfg(not(test))]
        let studio = std::env::current_exe()?;
        #[cfg(test)]
        let studio = std::env::var_os("BNO_STUDIO")
            .context("Set BNO_STUDIO to a compiled desktop executable")?;
        io::copy(&mut fs::File::open(studio)?, &mut exe)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            exe.as_file()
                .set_permissions(fs::Permissions::from_mode(0o700))?;
        }
        let exe = exe.into_temp_path();
        let mut child = crate::runtime::hidden(Command::new(&exe).arg(SWITCH))
            .current_dir(dir)
            .env_remove("GGML_BACKEND_PATH")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdout = child.stdout.take().context("Missing render pipe")?;
        let (tx, rx) = mpsc::sync_channel(32);
        thread::spawn(move || {
            let _ = replies(stdout, tx);
        });
        static REAPER: Once = Once::new();
        REAPER.call_once(|| {
            thread::spawn(|| {
                loop {
                    thread::sleep(Duration::from_secs(5));
                    if let Ok(mut slot) = WORKER.try_lock()
                        && slot.as_ref().is_some_and(|w| w.last.elapsed() >= IDLE)
                    {
                        *slot = None;
                    }
                }
            });
        });
        Ok(Self {
            key,
            child,
            _exe: exe,
            rx,
            last: Instant::now(),
        })
    }

    fn render(
        &mut self,
        g: &Generation,
        cancel: &AtomicBool,
        progress: &mut impl FnMut(u64, u64),
        previews: Option<&StepPreviews>,
    ) -> Result<Vec<u8>> {
        let mut request = serde_json::to_vec(&(g, previews.is_some()))?;
        ensure!(request.len() < MAX_REQUEST, "Oversized request");
        request.push(b'\n');
        self.child
            .stdin
            .as_mut()
            .context("Missing worker stdin")?
            .write_all(&request)?;
        loop {
            ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
            match self.rx.recv_timeout(Duration::from_millis(24)) {
                Ok(Reply::Step(n, t)) => progress(n, t),
                Ok(Reply::Preview(frame)) => {
                    if let Some(previews) = previews {
                        previews.publish(frame);
                    }
                }
                Ok(Reply::Pixels(buf)) => {
                    ensure!(
                        buf.len() == g.width as usize * g.height as usize * 3,
                        "Wrong pixel count"
                    );
                    self.last = Instant::now();
                    return Ok(buf);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => anyhow::bail!("Render worker stopped"),
            }
        }
    }
}

/// Stop the worker before training or other high-memory jobs.
pub fn release() {
    if let Ok(mut slot) = WORKER.lock() {
        *slot = None;
    }
}

/// Called after Generation::prepare has validated every file and request.
/// False means the caller should execute its prepared CLI command unchanged.
pub fn try_render(
    g: &Generation,
    exe: &Path,
    engines: &Path,
    prepared: &Prepared,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(u64, u64),
) -> Result<bool> {
    try_render_preview(g, exe, engines, prepared, cancel, progress, None)
}

pub(super) fn try_render_preview(
    g: &Generation,
    exe: &Path,
    engines: &Path,
    prepared: &Prepared,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(u64, u64),
    previews: Option<&StepPreviews>,
) -> Result<bool> {
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    let Ok(mut slot) = WORKER.lock() else {
        return Ok(false);
    };
    let Ok(key) = Key::new(g, exe, engines) else {
        *slot = None;
        return Ok(false);
    };
    if slot.as_ref().is_none_or(|w| w.key != key) {
        *slot = None;
        let Ok(worker) = Worker::start(key) else {
            return Ok(false);
        };
        *slot = Some(worker);
    }
    let result = slot.as_mut().unwrap().render(g, cancel, progress, previews);
    if cancel.load(Ordering::Relaxed) {
        *slot = None;
        anyhow::bail!("Canceled");
    }
    let Ok(buf) = result else {
        *slot = None;
        return Ok(false);
    };
    drop(slot);
    image::save_buffer(
        prepared.work.path().join("result.png"),
        &buf,
        g.width,
        g.height,
        image::ColorType::Rgb8,
    )?;
    Ok(true)
}

fn serve() -> Result<()> {
    let exe = std::env::current_exe()?;
    ensure!(
        exe.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|s| s.starts_with(".bno-worker-")),
        "Unexpected host"
    );
    let dir = exe.parent().context("No engine folder")?;
    check_libraries(dir)?;
    let mut stdin = io::stdin().lock();
    let mut session = None;
    loop {
        let mut line = Vec::new();
        let n = (&mut stdin)
            .take(MAX_REQUEST as u64)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(());
        }
        ensure!(line.last() == Some(&b'\n'), "Incomplete request");
        let (g, previews): (Generation, bool) = serde_json::from_slice(&line)?;
        g.validate()?;
        if session.is_none() {
            session = Some(native::Session::new(dir, &g)?);
        }
        let pixels = session.as_ref().unwrap().generate(&g, previews)?;
        let mut out = io::stdout().lock();
        writeln!(out, "rgb {} {:x}", pixels.len(), Sha256::digest(&pixels))?;
        out.write_all(&pixels)?;
        out.flush()?;
    }
}

/// The private subprocess must branch here before any UI or setup is started.
pub fn worker_entry() -> bool {
    if std::env::args_os().nth(1).as_deref() != Some(std::ffi::OsStr::new(SWITCH)) {
        return false;
    }
    let _ = serve();
    true
}
