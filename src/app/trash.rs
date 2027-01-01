//! Move one file to the desktop trash. A missing or uncooperative trash
//! service is an error. There is no permanent-delete fallback.
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) fn move_file(path: &Path) -> Result<()> {
    let path = std::path::absolute(path)?;
    let meta = path
        .symlink_metadata()
        .context("Cannot access the selected file.")?;
    ensure!(
        meta.is_file(),
        "Select a regular file. Folders and links are excluded."
    );
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        ensure!(
            meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0 == 0,
            "Windows links and cloud placeholders cannot be recycled here."
        );
        recycle::run(&path).context("Windows could not move this file to the Recycle Bin.")?;
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    desktop_trash(&path, &mut trash_command())?;
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    anyhow::bail!("Desktop trash is unavailable on this system.");
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    {
        ensure!(
            path.symlink_metadata()
                .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            "The operating system did not confirm that the file was moved."
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn trash_command() -> std::process::Command {
    let mut cmd = std::process::Command::new("/usr/bin/gio");
    cmd.arg("trash");
    cmd
}

#[cfg(target_os = "macos")]
fn trash_command() -> std::process::Command {
    std::process::Command::new("/usr/bin/trash")
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn desktop_trash(path: &Path, command: &mut std::process::Command) -> Result<()> {
    // Pass one absolute path, including any shell punctuation, as a literal
    // argument. Never ask the desktop to empty the trash or force an action.
    let result = command
        .arg(path)
        .output()
        .context("The desktop trash utility is unavailable. Use your file manager instead.")?;
    ensure!(
        result.status.success(),
        "The desktop could not move this file to Trash. Check the drive's trash support and permissions."
    );
    Ok(())
}

#[cfg(windows)]
mod recycle {
    use super::*;
    use std::{
        os::windows::ffi::OsStrExt,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };
    use windows::{
        Win32::{
            Foundation::E_ABORT,
            Storage::FileSystem::{GetDriveTypeW, GetVolumePathNameW},
            System::Com::{
                CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
                CoUninitialize,
            },
            UI::Shell::{
                FOF_ALLOWUNDO, FOF_NO_CONNECTED_ELEMENTS, FOF_NO_UI, FOF_NORECURSION,
                FOF_WANTNUKEWARNING, FOFX_EARLYFAILURE, FOFX_RECYCLEONDELETE, FileOperation,
                IFileOperation, IFileOperationProgressSink, IFileOperationProgressSink_Impl,
                IShellItem, SHCreateItemFromParsingName, SICHINT_CANONICAL,
                TSF_DELETE_RECYCLE_IF_POSSIBLE,
            },
        },
        core::{HRESULT, PCWSTR, Result as ComResult, implement},
    };

    // A pre-delete veto stops the Shell from retrying as a permanent delete
    // when a volume or a large model cannot be accommodated in the bin.
    #[implement(IFileOperationProgressSink)]
    struct RecycleOnly {
        expected: IShellItem,
        moved: Arc<AtomicBool>,
    }

    #[allow(non_snake_case)]
    impl IFileOperationProgressSink_Impl for RecycleOnly {
        fn PreDeleteItem(&self, flags: u32, item: Option<&IShellItem>) -> ComResult<()> {
            let Some(item) = item else {
                return Err(E_ABORT.into());
            };
            // SAFETY: Both shell items are live COM references for this callback.
            if flags & TSF_DELETE_RECYCLE_IF_POSSIBLE.0 as u32 == 0
                || unsafe { item.Compare(&self.expected, SICHINT_CANONICAL.0 as u32)? } != 0
            {
                return Err(E_ABORT.into());
            }
            Ok(())
        }
        fn PostDeleteItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            status: HRESULT,
            _: Option<&IShellItem>,
        ) -> ComResult<()> {
            status.ok()?;
            self.moved.store(true, Ordering::Release);
            Ok(())
        }
        fn StartOperations(&self) -> ComResult<()> {
            Ok(())
        }
        fn FinishOperations(&self, status: HRESULT) -> ComResult<()> {
            status.ok()
        }
        fn UpdateProgress(&self, _: u32, _: u32) -> ComResult<()> {
            Ok(())
        }
        fn ResetTimer(&self) -> ComResult<()> {
            Ok(())
        }
        fn PauseTimer(&self) -> ComResult<()> {
            Ok(())
        }
        fn ResumeTimer(&self) -> ComResult<()> {
            Ok(())
        }
        fn PreRenameItem(&self, _: u32, _: Option<&IShellItem>, _: &PCWSTR) -> ComResult<()> {
            Err(E_ABORT.into())
        }
        fn PostRenameItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            _: &PCWSTR,
            _: HRESULT,
            _: Option<&IShellItem>,
        ) -> ComResult<()> {
            Ok(())
        }
        fn PreMoveItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            _: Option<&IShellItem>,
            _: &PCWSTR,
        ) -> ComResult<()> {
            Err(E_ABORT.into())
        }
        fn PostMoveItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            _: Option<&IShellItem>,
            _: &PCWSTR,
            _: HRESULT,
            _: Option<&IShellItem>,
        ) -> ComResult<()> {
            Ok(())
        }
        fn PreCopyItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            _: Option<&IShellItem>,
            _: &PCWSTR,
        ) -> ComResult<()> {
            Err(E_ABORT.into())
        }
        fn PostCopyItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            _: Option<&IShellItem>,
            _: &PCWSTR,
            _: HRESULT,
            _: Option<&IShellItem>,
        ) -> ComResult<()> {
            Ok(())
        }
        fn PreNewItem(&self, _: u32, _: Option<&IShellItem>, _: &PCWSTR) -> ComResult<()> {
            Err(E_ABORT.into())
        }
        fn PostNewItem(
            &self,
            _: u32,
            _: Option<&IShellItem>,
            _: &PCWSTR,
            _: &PCWSTR,
            _: u32,
            _: HRESULT,
            _: Option<&IShellItem>,
        ) -> ComResult<()> {
            Ok(())
        }
    }

    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            // SAFETY: Created only after successful initialization on this thread.
            unsafe { CoUninitialize() }
        }
    }

    pub(super) fn run(path: &Path) -> Result<()> {
        const DRIVE_FIXED: u32 = 3;
        let path = path.canonicalize()?;
        // Rust canonical paths may have the extended prefix. The Shell
        // expects normal drive paths. Reject network and device names.
        let raw: Vec<u16> = path.as_os_str().encode_wide().collect();
        let prefix: Vec<u16> = r"\\?\".encode_utf16().collect();
        let raw = raw.strip_prefix(prefix.as_slice()).unwrap_or(&raw);
        ensure!(
            raw.len() >= 4
                && raw[1] == b':' as u16
                && raw[2] == b'\\' as u16
                && !raw[3..].contains(&(b':' as u16))
                && raw
                    .split(|&c| c == b'\\' as u16)
                    .all(|name| !matches!(name.last(), Some(32 | 46))),
            "Only local files with standard Windows paths can be recycled."
        );
        let wide: Vec<u16> = raw.iter().copied().chain([0]).collect();
        let name = PCWSTR(wide.as_ptr());
        let mut volume = vec![0u16; 32768];
        // SAFETY: Both buffers are live throughout the Shell calls. COM
        // references drop before the matching apartment guard.
        unsafe {
            GetVolumePathNameW(name, &mut volume)?;
            ensure!(
                GetDriveTypeW(PCWSTR(volume.as_ptr())) == DRIVE_FIXED,
                "This drive does not have a supported Recycle Bin."
            );
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
            let _apartment = Apartment;
            let item: IShellItem = SHCreateItemFromParsingName(name, None)?;
            let operation: IFileOperation =
                CoCreateInstance(&FileOperation, None, CLSCTX_INPROC_SERVER)?;
            operation.SetOperationFlags(
                FOF_ALLOWUNDO
                    | FOFX_RECYCLEONDELETE
                    | FOF_WANTNUKEWARNING
                    | FOF_NO_UI
                    | FOFX_EARLYFAILURE
                    | FOF_NORECURSION
                    | FOF_NO_CONNECTED_ELEMENTS,
            )?;
            let moved = Arc::new(AtomicBool::new(false));
            let sink: IFileOperationProgressSink = RecycleOnly {
                expected: item.clone(),
                moved: moved.clone(),
            }
            .into();
            operation.DeleteItem(&item, &sink)?;
            operation.PerformOperations()?;
            ensure!(
                !operation.GetAnyOperationsAborted()?.as_bool() && moved.load(Ordering::Acquire),
                "Windows canceled recycling. Check available Recycle Bin space."
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use std::fs;
    #[test]
    fn folders_and_missing_files_are_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        assert!(move_file(dir.path()).is_err());
        assert!(move_file(&dir.path().join("missing")).is_err());
        assert!(dir.path().is_dir());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn trash_rejects_links_and_never_falls_back_to_delete() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("model.safetensors");
        let link = root.path().join("linked.safetensors");
        fs::write(&path, b"one")?;
        std::os::unix::fs::symlink(&path, &link)?;
        assert!(move_file(&link).is_err());
        assert!(link.is_symlink());
        assert!(
            desktop_trash(
                &path,
                &mut std::process::Command::new(root.path().join("absent"))
            )
            .is_err()
        );
        assert_eq!(fs::read(&path)?, b"one");
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires /usr/bin/gio with desktop trash support"]
    fn isolated_trash_preserves_contents_and_neighbors() -> Result<()> {
        let root = tempfile::tempdir()?;
        let name = "--empty $ (猫).safetensors";
        let path = root.path().join(name);
        let neighbor = root.path().join("keep.safetensors");
        fs::write(&path, b"one")?;
        fs::write(&neighbor, b"two")?;
        let data = root.path().join("data");
        fs::create_dir(&data)?;
        let mut cmd = trash_command();
        cmd.env("HOME", root.path())
            .env("XDG_DATA_HOME", &data)
            .env("GIO_USE_VFS", "local");
        desktop_trash(&path, &mut cmd)?;
        assert!(!path.exists());
        assert_eq!(fs::read(data.join("Trash/files").join(name))?, b"one");
        assert_eq!(fs::read(&neighbor)?, b"two");
        Ok(())
    }
}
