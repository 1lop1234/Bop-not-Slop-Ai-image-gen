# Bop Not Slop

A Rust desktop studio for finding models, making images and training LoRAs. **Version 0.2.0**. Local generation and small training runs have been exercised on Linux CPU. Windows x64 has been cross compiled. Windows runtime, macOS and GPU behavior still need hardware testing.

**[Download BopNotSlop.exe for Windows x64](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop.exe)** · [Linux x64](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop-Linux-x64) · [Release notes](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/releases/latest)

![Discover in BNO 0.2.0 before the online listings load](docs/discover.png)

## What's new in 0.2.0

BNO puts the fox, navigation and window controls directly on the background. Drag the open space along the top to move the window. Double click it to maximize or restore. Drag an edge or corner to resize.

- [Discover and Library](docs/CATALOG.md) share tag, creator, availability and compatibility filters. Choose Grid, Galaxy or List for Civitai, Civitai.red, Tensor.Art and TensorHub. Eligible Civitai files install directly. Tensor listings let you save a reference and link a permitted local file.
- [Create](docs/GENERATION.md) adds Live Canvas, four step LCM previews, ControlNet, regional prompts, high resolution sampling, automatic face or hand detail and upscaling. Import supported BNO and Forge PNG settings or explicitly include a recipe in a PNG.
- **Export** in Create or **Export image** in History saves PNG, lossless WebP, adjustable JPEG, TIFF or BMP. Settings are private unless you choose **PNG with settings**.
- [Train](docs/TRAINING.md) adds four goals, [local captioning](docs/CAPTIONING.md), dataset checks and checkpoint comparisons. Aspect ratios, subject weighting, saved encodings and full optimizer recovery require the [v2 worker](docs/ENGINE.md).
- BNO snapshots valid settings at launch in `studio.previous.json`. If the saved workspace becomes corrupt, BNO preserves the damaged file and restores the last readable snapshot when available. Interrupted jobs wait for you to retry them. Back up your images and models separately.

The app installs the new CPU trainer on supported x64 systems. See [hardware and VRAM](docs/HARDWARE.md), [development checks](docs/BUILD.md) and [verification results](docs/VERIFICATION.md).

## Start here

1. Download and open **BopNotSlop.exe**. On Linux, allow the downloaded file to run as a program first. Keep the computer online for initial setup. The studio opens immediately and queues a verified renderer and trainer in the background. You can keep browsing while they download. The queue shows download progress. Model weights are separate. No archive extraction, Python, batch file or administrator install is required. The Windows preview is unsigned.
2. **Already have models?** Add your existing Forge folder in Library. The app reads supported SafeTensors and GGUF files in place. **Starting fresh?** Review the optional SDXS model card in Setup and download the 683 MB starter for quick drafts. It works best at 512 × 512 with one step and CFG 1. Use a standard matching base for LoRAs.
3. In **Create**, choose your checkpoint, write a prompt and generate. Open Queue for progress and cancellation. History saves the output and recipe locally. Use the same seed to compare changes.
4. To train, open **Train** and choose an ordinary folder with at least three pictures. Select repeats in the interface. For SD 1.5, **Setup → Prepare training files** downloads a verified 2.14 GB training base. Other configurations fetch uncached weights through the trainer and need several GB of storage. The CPU trainer is slow and memory intensive. Read the [training guide](docs/TRAINING.md) before a large job.

## Setup and updates

The studio checks GitHub Releases at launch if the last successful check was at least 24 hours ago. An open session also checks when the interval expires. A failed check leaves local work available and retries after an hour. Choose **Setup → Check now** for a manual check, or turn off **Check for updates daily**. A newer stable version shows a banner linking to the official release page. Quit the app and replace the executable when convenient. It never silently installs a new app.

First setup tries Vulkan where available and falls back to CPU on supported x64 hosts. You can switch to CUDA in Setup. Existing engine selections stay intact. If an installation was interrupted, open **Queue → Retry**. You can also choose **Setup → Set up missing components**. If you moved a previously selected worker, choose its new path in Setup.

**Upgrading from 0.1.x**  In 0.1.1 use **Setup → Check now** to find the release. Close the old app, replace the executable and launch it under the same OS account. BNO upgrades its managed x64 CPU trainer in the background. Custom trainer paths stay selected. Keep the old folder if Setup shows an engine there, or use Setup to install a managed copy before removing it. Local settings, projects and library entries remain in the user data directory.

## What's in the studio

| Workspace | Actions |
| --- | --- |
| Discover | Browse popular model cards, explore the galaxy, group by provider, arrange by date or switch to a list. Filter by checkpoint family, search by creator or tag, inspect versions and save favorites. |
| Library | Index files in place, open source links and use installed weights. Downloads check size, SHA-256 and SafeTensors structure. |
| Create | Control prompts, seed, size, sampler, schedule, LoRA strengths, trigger words and optional memory settings. Add an image or mask. Select face or hand detection and review the rectangles before refining. |
| Train | Inspect images and captions, set a trigger and repeats, see an estimated GPU memory budget, train a style adapter, resume from a weight checkpoint or export a Kohya dataset config. |
| History | Compare outputs, branch a run, restore prompts or models independently, undo a settings restore and export an image or JSON recipe. |
| Queue | Review timings and failures, stop a job or retry an interrupted run. One queued worker runs at a time. |
| Setup | Manage renderer and trainer paths, starter weights, session tokens and motion. Reveal the workspace folder to back it up. |

**Controls**  Drag the galaxy to turn it. Scroll to zoom and double click to reset the view. Use the arrow keys to select models, the slash key to search and Enter to search online. Drop model files onto the app, images onto Create or an image folder onto Train.

**Discovery** opens a popular grid. Choose a platform or search across enabled sources. Use **Install** for eligible Civitai files. Tensor.Art and TensorHub support saving listings to Library and linking an authorized local file when the provider publishes matching metadata. Search on those two sites filters their public recommendations. The [catalog guide](docs/CATALOG.md) covers search limits, caching and provider access.

**Privacy and recovery**  The app stores local paths, prompts, settings and job history in the user data folder. Back it up together with any referenced models. Credentials are session only. The portable JSON and optional PNG recipe include prompts and model filenames. Review them before sharing. The recipe excludes directory paths, keys, source images and weights. Imports resolve local files only and never launch a job. Reattach image inputs and separate components when needed. Existing results survive a restart. Interrupted jobs wait for manual retry. The v1 trainer restores adapter weights and the step number. V2 can also restore optimizer state when the numbered checkpoint has a matching `.bnostate` file.

## For developers

The desktop shell uses [eframe and egui 0.32.3](https://docs.rs/eframe/0.32.3/eframe/), a native OpenGL window and a procedural model map. A supervised [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1352-400a530) C++ worker performs generation. The separate Rust training worker uses [Plakat 7.21.0](https://github.com/vulogov/plakat/releases/tag/v7.21.0) and Candle. All model downloads are separate from the source tree.

Install Rust 1.95.0 and a native linker. Use a desktop with OpenGL and a display. Linux builds also need a compatible X11 or Wayland environment and a desktop portal for file dialogs. The verified Linux build host was Debian 13 x64.

```sh
cargo test --locked
cargo build --release --locked
```

The default build produces the studio in `target/release`. It uses the same first run setup as the downloads. To build a custom Rust training executable, use [the trainer build instructions](docs/TRAINING.md) and select the result in Setup. The Bash script is a maintainer build tool.

- [Update policy, downloads and checksums](docs/UPDATES.md)
- [Checks and performance](docs/VERIFICATION.md)
- [Renderer, models and refinement](docs/GENERATION.md)
- [Catalog behavior and recovery](docs/CATALOG.md)
- [Trainer build and limitations](docs/TRAINING.md)
- [Worker dependencies and redistribution](docs/trainer-licenses/README.md)
- [Open Sans credit](assets/OpenSans-NOTICE.txt) and [license](assets/OpenSans-LICENSE.txt)

Models are subject to separate terms. Review each source and creator's permissions before downloading, training or sharing. Only select executables from sources you trust.
