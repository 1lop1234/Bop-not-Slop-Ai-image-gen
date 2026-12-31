# Getting the studio

[Download the Windows x64 EXE](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop.exe) or [download the Linux x64 app](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop-Linux-x64). The Windows preview is unsigned. GitHub also lists source archives for developers. You can skip those when installing.

## Welcome to 0.3.0

The welcome card appears once for new and existing workspaces. Returning users keep their saved page and settings. Suggested Forge and ComfyUI folders start unchecked. Select one or more, choose a different folder, or drop a folder on the card. **Add selected** reads supported files in place. BNO selects a single detected base if Create has no selection. Folders never add a whole stack of LoRAs. **Discover models** goes to the online grid. Skip the card with Escape or **Skip for now** and reopen it from **Setup → Reopen welcome**.

**Set up for me** suggests a base model and an optional LoRA for anime, photos or illustration. Choose a folder, check the size and read the creator terms. Confirm to start the downloads. **Choose my own** opens Discover.

An image engine prepares in the background. Cancel it on the card or in Queue. **Change engine** opens the options for other compatible builds. Open Train and choose **Install trainer** to install the default trainer, or **Choose another trainer** to see other options. **Set up missing components** in Setup still installs both if missing. Previously selected engines remain selected, including locally configured builds. The existing one time upgrade for older managed trainers still applies.

**Update and restart** appears in the banner and Setup when a new stable version is available for Windows x64 or Linux x64. Wait for jobs, captioning and folder scans to finish. BNO checks the version again, downloads the matching program into the app folder, verifies its SHA-256 against the versioned checksum list and saves the workspace before restart. You can cancel before installation. Both the program and checksum come from the project over HTTPS. There is no independent publisher signature.

Keep BNO in a writable directory. The previous executable stays beside the app in a folder named `BNO-previous-…`. If spawning the replacement fails, BNO attempts to restore the original. If the new version starts and later fails, close it and open the previous copy. Workspace data lives separately. If you are using 0.2.0 or earlier, close BNO and replace the executable manually once to get the in-app installer. Keep the same operating system account to reuse your workspace.

Before restarting for an update, finish any open file dialogs, exports and library saves. If a selected engine or model is unavailable, reconnect its drive and choose **Check again**, or locate a replacement. The previous selection is preserved until you choose another file.

## Checking for updates

BNO checks the [latest stable GitHub Release](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/releases/latest) at launch when due and every 24 hours while open. The request includes the app version and excludes prompts, images, file paths and provider keys. Failed checks retry after an hour. Use **Setup → Check now** or turn off **Check for updates daily**.

On first launch, BNO checks downloaded components against pinned sizes and SHA-256 hashes. If setup was interrupted, open **Queue → Retry**. Custom engine paths stay selected. The managed CPU trainer from 0.1.1 upgrades to v2 once on supported x64 systems. Keep any old directory that still contains selected components.

## Version 0.3.0 files

- [Checksums](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/blob/downloads/v0.3.0/SHA256SUMS.txt)
- [Platform notices and versioned downloads](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/tree/downloads/v0.3.0)
- [Corresponding trainer source](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/v0.3.0/trainer-source.tar.gz) and [worker licenses](trainer-licenses/README.md)
- [Previous release](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/releases/tag/v0.2.0)

## Maintainer checklist

1. Set the app version in Cargo.toml and refresh the package entry in Cargo.lock. Preserve dependency pins. If changing a worker, publish its versioned files and matching sources and notices first. For Bop trainer binaries use gzip with the original filename and timestamp omitted. Pin the commit, sizes and hashes in src/training/managed.rs. Keep old commits and files available.
2. Build and run the [checks](VERIFICATION.md) with the pinned toolchain. Verify a fresh profile, offline reuse and an upgrade. Check the versioned links in Setup and the documentation.
3. Put the new files, notices and SHA256SUMS.txt under the version folder on the downloads branch and refresh the two app files at its root. Verify the public downloads against the local builds. The installer expects exactly one SHA-256 entry for each of `BopNotSlop.exe` and `BopNotSlop-Linux-x64` in `downloads/vX.Y.Z/SHA256SUMS.txt`.
4. Publish a normal GitHub Release tagged vX.Y.Z at the tested source commit. Link the versioned apps and notices in the release notes. Commits alone, drafts and releases marked as prereleases do not trigger the banner. Run the live update check after publishing.
