//! Private ABI for stable-diffusion.cpp 400a53052b71177602590abfb33f8a39829d7d0a.
//! Review include/stable-diffusion.h and docs/guides/c_api.md for each update.
//! Only used by the supervised worker after verifying the library and plugins.
use super::*;
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_void};

type Handle = *mut c_void;
type Const = *const c_void;

#[repr(C)]
struct Lora {
    high_noise: bool,
    weight: f32,
    path: *const c_char,
}

#[repr(C)]
struct Progress {
    stage: *const c_char,
    detail: *const c_char,
    unit: *const c_char,
    completed: i64,
    total: i64,
    data: Const,
}

// Matches sd_progress_options_t and sd_sampling_progress_t in 400a530.
#[repr(C)]
struct PreviewOptions {
    mode: *const c_char,
    interval: i32,
    denoised: bool,
    noisy: bool,
}
#[repr(C)]
struct ProgressOptions {
    console: bool,
    preview: PreviewOptions,
}
#[repr(C)]
struct Frames {
    count: i32,
    frames: *const Const,
}
#[repr(C)]
struct Sampling {
    pass: i32,
    seconds: f32,
    denoised: Frames,
    noisy: Frames,
}

// The engine borrows Progress only for this call. Never unwind into C.
unsafe extern "C" fn progress(event: *const Progress, data: Handle) {
    let Some(p) = (unsafe { event.as_ref() }) else {
        return;
    };
    if p.total > 0
        && p.completed >= 0
        && !p.stage.is_null()
        && unsafe { CStr::from_ptr(p.stage) } == c"sampling"
    {
        let mut out = io::stdout().lock();
        // SAFETY: only a sampling callback carries Sampling. The API lives
        // at a stable address until after the context is destroyed. Copy the
        // borrowed RGB bytes into the pipe before returning to the renderer.
        if let Some(api) = unsafe { data.cast::<Api>().as_ref() }
            && let Some(sample) = unsafe { p.data.cast::<Sampling>().as_ref() }
            && sample.denoised.count == 1
            && !sample.denoised.frames.is_null()
        {
            let t = unsafe { *sample.denoised.frames };
            if !t.is_null()
                && unsafe {
                    (api.sd_tensor_type)(t) == 1
                        && (api.sd_tensor_rank)(t) == 3
                        && (api.sd_tensor_dim)(t, 0) == 3
                }
            {
                let (w, h) = unsafe { ((api.sd_tensor_dim)(t, 1), (api.sd_tensor_dim)(t, 2)) };
                let edge = i64::from(super::MAX_EDGE);
                if (1..=edge).contains(&w) && (1..=edge).contains(&h) {
                    let len = (w * h * 3) as usize;
                    let ptr = unsafe { (api.sd_tensor_data)(t) }.cast::<u8>();
                    if !ptr.is_null() && unsafe { (api.sd_tensor_byte_size)(t) } == len {
                        let _ = writeln!(out, "preview {w} {h}");
                        let _ = out.write_all(unsafe { std::slice::from_raw_parts(ptr, len) });
                    }
                }
            }
        }
        let _ = writeln!(out, "step {} {}", p.completed, p.total);
        let _ = out.flush();
    }
}

unsafe extern "C" fn discard_log(_: i32, _: *const c_char, _: Handle) {}

macro_rules! api {
    ($($symbol:ident($($arg:ty),*) -> $ret:ty;)*) => {
        struct Api {
            _lib:Library,
            $($symbol:unsafe extern "C" fn($($arg),*)->$ret,)*
        }
        impl Api {
            fn open(path:&Path)->Result<Self> {
                // SAFETY: absolute path in our pinned distribution, SHA-256
                // checked before entry. Types below mirror the C header. The
                // library outlives all function pointers and borrowed data.
                #[cfg(windows)]
                let lib:Library=unsafe{
                    use libloading::os::windows as win;
                    win::Library::load_with_flags(path,win::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|win::LOAD_LIBRARY_SEARCH_SYSTEM32)?
                }.into();
                #[cfg(not(windows))]
                let lib=unsafe {Library::new(path)}?;
                unsafe {Ok(Self {$($symbol:*lib.get(stringify!($symbol).as_bytes())?,)* _lib:lib})}
            }
        }
    }
}

api! {
    sd_set_log_callback(unsafe extern "C" fn(i32,*const c_char,Handle),Handle,bool)->();
    sd_ctx_opt_create()->Handle;
    sd_img_gen_opt_create()->Handle;
    sd_opt_free(Handle)->();
    sd_opt_set_int(Handle,*const c_char,i64)->i32;
    sd_opt_set_bool(Handle,*const c_char,bool)->i32;
    sd_opt_set_float(Handle,*const c_char,f64)->i32;
    sd_opt_set_string(Handle,*const c_char,*const c_char)->i32;
    sd_opt_set_loras(Handle,*const c_char,*const Lora,usize)->i32;
    sd_ctx_create(Const,*mut Handle)->i32;
    sd_ctx_free(Handle)->();
    sd_ctx_set_progress_callback(Handle,unsafe extern "C" fn(*const Progress,Handle),Handle,Const)->i32;
    sd_generate_image(Handle,Const,*mut Handle)->i32;
    sd_result_free(Handle)->();
    sd_result_get_image(Const,usize)->Const;
    sd_tensor_type(Const)->i32;
    sd_tensor_rank(Const)->usize;
    sd_tensor_dim(Const,usize)->i64;
    sd_tensor_byte_size(Const)->usize;
    sd_tensor_data(Const)->Const;
}

fn check(code: i32) -> Result<()> {
    ensure!(code == 0, "Native renderer failed ({code})");
    Ok(())
}

struct Options<'a>(&'a Api, Handle);

impl Drop for Options<'_> {
    fn drop(&mut self) {
        unsafe { (self.0.sd_opt_free)(self.1) }
    }
}
impl Options<'_> {
    fn string(&self, key: &CStr, value: &str) -> Result<()> {
        // All setters copy their inputs before returning.
        let text = CString::new(value)?;
        check(unsafe { (self.0.sd_opt_set_string)(self.1, key.as_ptr(), text.as_ptr()) })
    }
    fn int(&self, key: &CStr, value: u32) -> Result<()> {
        check(unsafe { (self.0.sd_opt_set_int)(self.1, key.as_ptr(), value.into()) })
    }
}

struct Image<'a>(&'a Api, Handle);
impl Drop for Image<'_> {
    fn drop(&mut self) {
        unsafe { (self.0.sd_result_free)(self.1) }
    }
}

pub(super) struct Session {
    api: Box<Api>,
    ctx: Handle,
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { (self.api.sd_ctx_free)(self.ctx) }
    }
}

impl Session {
    pub(super) fn new(dir: &Path, g: &Generation) -> Result<Self> {
        let name = if cfg!(windows) {
            "stable-diffusion.dll"
        } else {
            "libstable-diffusion.so"
        };
        let api = Api::open(&dir.join(name))?;
        let null = std::ptr::null_mut();
        unsafe { (api.sd_set_log_callback)(discard_log, null, false) };
        let params = Options(&api, unsafe { (api.sd_ctx_opt_create)() });
        ensure!(!params.1.is_null(), "Missing native options");
        params.string(c"model_path", g.model.to_str().context("Unsupported path")?)?;
        if g.threads > 0 {
            params.int(c"n_threads", g.threads)?;
        }
        if g.backend != "auto" {
            params.string(c"backend", &g.backend)?;
        }
        check(unsafe { (api.sd_opt_set_bool)(params.1, c"enable_mmap".as_ptr(), true) })?;
        let mut ctx = null;
        check(unsafe { (api.sd_ctx_create)(params.1, &mut ctx) })?;
        ensure!(!ctx.is_null(), "Missing native context");
        drop(params);
        Ok(Session {
            api: Box::new(api),
            ctx,
        })
    }

    pub(super) fn generate(&self, g: &Generation, previews: bool) -> Result<Vec<u8>> {
        let a = self.api.as_ref();
        let options = ProgressOptions {
            console: false,
            preview: PreviewOptions {
                mode: c"proj".as_ptr(),
                interval: 1,
                denoised: true,
                noisy: false,
            },
        };
        // The pinned library copies the options and invokes the callback
        // synchronously. Disable it on subsequent non-preview requests.
        let (data, options) = if previews {
            (
                std::ptr::from_ref(a).cast_mut().cast(),
                std::ptr::from_ref(&options).cast(),
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null())
        };
        check(unsafe { (a.sd_ctx_set_progress_callback)(self.ctx, progress, data, options) })?;
        let p = Options(a, unsafe { (a.sd_img_gen_opt_create)() });
        ensure!(!p.1.is_null(), "Missing generation options");
        p.string(c"prompt", &g.prompt)?;
        p.string(c"negative_prompt", &g.negative)?;
        p.int(c"width", g.width)?;
        p.int(c"height", g.height)?;
        p.int(c"seed", g.seed)?;
        p.int(c"sample.steps", g.steps)?;
        check(unsafe {
            (a.sd_opt_set_float)(p.1, c"sample.guidance.txt_cfg".as_ptr(), g.cfg.into())
        })?;
        if g.sampler != "auto" {
            p.string(c"sample.method", &g.sampler)?;
        }
        if g.scheduler != "auto" {
            p.string(c"sample.scheduler", &g.scheduler)?;
        }
        if g.cache != "off" {
            p.string(c"cache.mode", &g.cache.replace('-', "_"))?;
        }

        let mut paths = Vec::new();
        let mut adapters = Vec::new();
        for l in g.loras.iter().filter(|l| l.weight != 0.0) {
            let path = CString::new(l.path.to_str().context("Unsupported path")?)?;
            adapters.push(Lora {
                high_noise: false,
                weight: l.weight,
                path: path.as_ptr(),
            });
            paths.push(path);
        }
        if !adapters.is_empty() {
            // All CString allocations stay live through the setter.
            check(unsafe {
                (a.sd_opt_set_loras)(p.1, c"loras".as_ptr(), adapters.as_ptr(), adapters.len())
            })?;
        }
        let mut result = std::ptr::null_mut();
        check(unsafe { (a.sd_generate_image)(self.ctx, p.1, &mut result) })?;
        ensure!(!result.is_null(), "Missing generation result");
        let result = Image(a, result);
        let img = unsafe { (a.sd_result_get_image)(result.1, 0) };
        let count = g.width as usize * g.height as usize * 3;
        // SAFETY: image is a borrowed tensor owned by result. Check U8,
        // contiguous [C,W,H] shape, exact length and pointer before copying.
        unsafe {
            ensure!(
                !img.is_null()
                    && (a.sd_tensor_type)(img) == 1
                    && (a.sd_tensor_rank)(img) == 3
                    && (a.sd_tensor_dim)(img, 0) == 3
                    && (a.sd_tensor_dim)(img, 1) == i64::from(g.width)
                    && (a.sd_tensor_dim)(img, 2) == i64::from(g.height)
                    && (a.sd_tensor_byte_size)(img) == count,
                "Unexpected tensor"
            );
            let pixels = (a.sd_tensor_data)(img).cast::<u8>();
            ensure!(!pixels.is_null(), "Missing pixels");
            Ok(std::slice::from_raw_parts(pixels, count).to_owned())
        }
    }
}
