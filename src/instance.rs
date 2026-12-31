//! Claim the workspace before initializing the event loop or graphics backend.
use std::{
    fs::{self, File, TryLockError},
    io,
    path::PathBuf,
};

pub struct Workspace {
    root: PathBuf,
    lock: File,
}

impl Workspace {
    /// Only a live holder of the existing studio.lock file is a normal second launch.
    pub fn claim(root: PathBuf) -> io::Result<Option<Self>> {
        fs::create_dir_all(&root)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join("studio.lock"))?;
        match lock.try_lock() {
            Ok(()) => Ok(Some(Self { root, lock })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }

    pub fn into_parts(self) -> (PathBuf, File) {
        (self.root, self.lock)
    }
}

#[cfg(windows)]
pub fn activate() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        FLASHW_TRAY, FLASHWINFO, FindWindowW, FlashWindowEx, IsIconic, SW_RESTORE,
        SetForegroundWindow, ShowWindowAsync,
    };
    let title: Vec<_> = super::APP_NAME.encode_utf16().chain([0]).collect();
    // SAFETY: Both strings are NUL-terminated and live through FindWindowW. Win32
    // checks the window handle on each call, including if the owner just closed.
    unsafe {
        // Restrict the lookup to winit 0.30's native window class and BNO title.
        let hwnd = FindWindowW(windows_sys::w!("Window Class"), title.as_ptr());
        if hwnd.is_null() {
            // The first click can still be starting its window.
            return;
        }
        if IsIconic(hwnd) != 0 {
            ShowWindowAsync(hwnd, SW_RESTORE);
        }
        if SetForegroundWindow(hwnd) == 0 {
            // Windows may decline a focus change. Notify via the taskbar instead.
            FlashWindowEx(&FLASHWINFO {
                cbSize: size_of::<FLASHWINFO>() as u32,
                hwnd,
                dwFlags: FLASHW_TRAY,
                uCount: 3,
                dwTimeout: 0,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_launch_keeps_the_first_lock_until_studio_closes() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("workspace");
        let claim = || Workspace::claim(root.clone());
        let workspace = claim()?.unwrap();
        assert!(claim()?.is_none());
        let studio = crate::app::Studio::from_workspace(
            &eframe::egui::Context::default(),
            workspace,
            std::time::Instant::now(),
        )?;
        assert!(claim()?.is_none());
        drop(studio);
        assert!(claim()?.is_some());
        Ok(())
    }

    #[test]
    fn older_versions_still_exclude_another_writer() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let lock = File::create(root.join("studio.lock"))?;
        fs2::FileExt::try_lock_exclusive(&lock)?;
        assert!(Workspace::claim(root.into())?.is_none());
        drop(lock);
        assert!(Workspace::claim(root.into())?.is_some());
        Ok(())
    }

    #[test]
    fn invalid_lock_path_remains_a_startup_error() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        fs::create_dir(dir.path().join("studio.lock"))?;
        assert!(Workspace::claim(dir.path().into()).is_err());
        Ok(())
    }
}
