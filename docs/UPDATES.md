# Getting the studio

[Download the Windows x64 EXE](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop.exe) or [download the Linux x64 app](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop-Linux-x64). The Windows preview is unsigned. GitHub also lists source archives for developers. You can skip those when installing.

## First launch

Open the downloaded file with an internet connection. The window opens before background setup starts. **Queue** shows progress and has a Retry action. The studio shows download sizes in Setup. Allow extra space for unpacking and for a CPU renderer if the Vulkan device check fails. Choose the larger CUDA renderer separately in **Setup** if needed.

The studio downloads a pinned [renderer](GENERATION.md) and [trainer](TRAINING.md) and checks each download against the expected size and SHA-256. The Bop trainer is also checked after decompression. The setup jobs run under your user account. The app stores installed components under its data folder and remembers their paths. Select **Setup → Show data folder** to see this folder. Opening the app again reuses your selections. It will not automatically run a trainer just because it is next to the app.

If setup was interrupted, select **Queue → Retry**. For empty engine selections you can also choose **Setup → Set up missing components**. If a previously selected executable was moved or deleted, use the corresponding **Install** or **Locate** button in Setup. Only locate executables you trust.

Add existing model files in **Library** or review the available model cards in Setup. Your first image requires a checkpoint. Training requires the base weights for your chosen family. These large files have separate terms and are excluded from automatic first launch setup.

## New versions

Version 0.1.0 users need to download the new app once. Quit the previous app before replacing it. Keep any older folder that still contains a selected engine, or install a managed copy in Setup first.

From 0.1.1, the studio asks [GitHub for the latest release](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/releases/latest) after launch when due, and again after 24 hours if still open. The request uses the public release API without a token. It sends the app version in its user agent and does not include prompts, file paths, images or provider keys. Check times and the last known version are saved locally. Offline checks retry after one hour while the app is running. Local jobs can continue.

Use **Setup → Check now** at any time. Clear **Check for updates daily** to disable automatic checks. A banner links to the official release page when a newer stable version is available. Finish any work, close the studio and replace its executable to install it. A check never replaces programs, updates model files or restarts a running job.

### Upgrading from 0.1.1

Open **Setup → Check now** or wait for the daily check. Follow the release link, download the correct app, quit the old version and replace it. Keep your existing data folder. Version 0.2.0 automatically queues trainer v2 once if it recognizes the managed 0.1.1 CPU trainer. The old trainer remains selected until the new worker passes both checksums. If the download fails, use **Queue → Retry**. A manually configured trainer outside the old managed path stays selected.

## Version 0.2.0 files

- [Checksums](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/blob/downloads/v0.2.0/SHA256SUMS.txt)
- [Platform notices and versioned downloads](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/tree/downloads/v0.2.0)
- [Corresponding trainer source](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/v0.2.0/trainer-source.tar.gz) and [worker licenses](trainer-licenses/README.md)

## Maintainer checklist

1. Set the app version in Cargo.toml and refresh the package entry in Cargo.lock. Preserve dependency pins. If changing a worker, publish its versioned files and matching sources and notices first. For Bop trainer binaries use gzip with the original filename and timestamp omitted. Pin the commit, sizes and hashes in src/training/managed.rs. Keep old commits and files available.
2. Build and run the [checks](VERIFICATION.md) with the pinned toolchain. Verify a fresh profile, offline reuse and an upgrade. Check the versioned links in Setup and the documentation.
3. Put the new files, notices and SHA256SUMS.txt under the version folder on the downloads branch and refresh the two app files at its root. Verify the public downloads against the local builds.
4. Publish a normal GitHub Release tagged vX.Y.Z at the tested source commit. Link the versioned apps and notices in the release notes. Commits alone, drafts and releases marked as prereleases do not trigger the banner. Run the live update check after publishing.
