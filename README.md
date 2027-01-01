# Bop Not Slop

A Rust desktop studio for finding models, making images and training LoRAs. **Version 0.4.0**. Local generation and small training runs have been exercised on Linux CPU. Windows x64 has been cross compiled. Windows runtime, macOS and GPU behavior still need hardware testing.

**[Download BopNotSlop.exe for Windows x64](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop.exe)** · [Linux x64](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/BopNotSlop-Linux-x64) · [Release notes](https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/releases/latest)

![Discover in BNO 0.2.0 before the online listings load](docs/discover.png)

## What’s new in 0.4.0

- **[ADetailer](docs/GENERATION.md#adetailer)** is in Create under Sampling. Refine faces, hands or people using up to eight ordered passes. Each has its own detector, prompts, mask settings, inpainting options and ControlNet controls. BNO runs this locally with its native engine.
- **Step previews** show the image taking shape. **Steps** sets the sampling length and **Batch count** queues up to 100 images, one at a time. **Interrupt** stops the current image and cancels the remaining batch.
- **LoRA recovery** names the adapter when the engine cannot match its weights. Try another checkpoint in Create or retry without the affected LoRA in Queue. Anima adapters using supported Kohya names are translated in a temporary copy.
- **Uninstall** in Create, Library or Discover offers to keep the file or move it to the system trash.

On 0.3.0 or 0.3.1, choose **Setup → Check now → Update and restart**. Earlier versions need a one-time manual replacement.

## Features introduced in 0.3.1

- **[Set up Anima](docs/GENERATION.md#anima-setup)** appears in Create when a supported split Anima model needs a text encoder or VAE. BNO looks for verified files first. You choose whether to download any missing files.
- **Library** now offers **Use in Create** directly on cards and list rows. **Delete** opens a confirmation where you can keep the file or move it to the system trash.
- **New model downloads** use the model name, version and a short identifier. Existing files keep their paths, including those used by saved projects.
- **Queue** shows the specific model part the renderer could not load when the engine provides that detail.

## Features introduced in 0.3.0

BNO shows **Welcome to BNO** once for new and existing workspaces. New workspaces start in Create. Existing workspaces keep their saved page and settings. Use **Setup → Reopen welcome** to bring the card back.

- Opening BNO again leaves the running session in control of its queue. On Windows, BNO tries to restore the existing window or flash its taskbar icon.
- **Character reference** stays hidden until BNO supports a published model and you select that verified checkpoint. No model in this build enables it. Character LoRA training remains available.
- **Set up for me** on Welcome suggests a base model and an optional LoRA for anime, photos or illustration. Review creator terms and size, choose a location and confirm once. **Choose my own** opens Discover without these recommendation limits.
- **Variations** in Create lets you replace highlighted text with lines you type, vary a seed or compare LoRA strengths. [Preview and lock the settings](docs/GENERATION.md#variations) before queuing the set.
- **Try the starter model** opens the model card and download size from Welcome or an empty Create page. You decide whether to download. **Queue** lets you use a completed model in Create.
- **History** shows thumbnails and favorites. Compare images side by side or with a slider and open a saved recipe as a new branch. **Export → Save to Pictures** writes a new copy in Pictures/BNO without a file dialog.
- BNO reports skipped files during import and preserves a damaged library index before attempting recovery. Update and restart waits for pending saves and exports.
- **Discover** searches enabled platforms after a one second pause or immediately on Enter. Tags and creators move into removable filters below the search box. Turn off **Filters → Search after a pause** for manual searches.
- **Test image speed** appears once in the bottom right when your engine and model are ready on supported hardware. You can also open it from **Setup → Hardware**. You choose whether to run the [CPU thread comparison](docs/HARDWARE.md) and apply a change.
- **Add folder** and **Add file** are available under Base model and LoRA stack. BNO scans subfolders in place. Drag the inner edge of a sidebar to resize it. Each prompt scrolls separately after it reaches its height limit.
- **Choose LoRA** searches all local LoRAs. Matching model types appear first. Related and unknown types are selectable. If the types look incompatible, review the warning and choose **Try anyway** for that pairing in this session. A renderer can still reject or ignore the weights.
- The image engine prepares in the background. Use **Train → Install trainer** when needed. Manual engine choices are still available in Setup.
- **Train → Training base** follows the supported checkpoint in Create for new projects. Pin a file or choose standard weights from the same menu. Local checkpoints require the v2 trainer and temporary disk space. See [local training bases](docs/TRAINING.md#choose-the-training-base).
- **Update and restart** installs a newer stable release on supported Windows and Linux x64 systems. See [updates and recovery](docs/UPDATES.md) for the transition from 0.2.0.

## Studio features

BNO puts the fox, navigation and window controls directly on the background. Drag the open space along the top to move the window. Double click it to maximize or restore. Drag an edge or corner to resize.

- [Discover and Library](docs/CATALOG.md) share tag, creator, availability and compatibility filters. Choose Grid, Galaxy or List for Civitai, Civitai.red, Tensor.Art and TensorHub. Eligible Civitai files install directly. Tensor listings let you save a reference and link a permitted local file.
- [Create](docs/GENERATION.md) adds Live Canvas, four step LCM previews, ControlNet, regional prompts, high resolution sampling, automatic detail passes and upscaling. Import supported BNO and Forge PNG settings or explicitly include a recipe in a PNG.
- **Export** in Create or **Export image** in History saves PNG, lossless WebP, adjustable JPEG, TIFF or BMP. Settings are private unless you choose **PNG with settings**.
- [Train](docs/TRAINING.md) adds four goals, [local captioning](docs/CAPTIONING.md), dataset checks and checkpoint comparisons. Aspect ratios, subject weighting, saved encodings and full optimizer recovery require the [v2 worker](docs/ENGINE.md).
- BNO snapshots valid settings at launch in `studio.previous.json`. If the saved workspace becomes corrupt, BNO preserves the damaged file and restores the last readable snapshot when available. Interrupted jobs wait for you to retry them. Back up your images and models separately.

Install the CPU trainer from Train on supported x64 systems. See [hardware and VRAM](docs/HARDWARE.md), [development checks](docs/BUILD.md) and [verification results](docs/VERIFICATION.md).

## Get started

1. Download and open **BopNotSlop.exe**. On Linux, allow the downloaded file to run as a program first. Keep the computer online for initial setup. The image engine downloads in the background. You can browse while it downloads. Open Queue to see progress or cancel. Model weights are separate. No archive extraction, Python, batch file or administrator install is required. The Windows preview is unsigned.
2. **Already have models?** Add your existing folder in Welcome or Create. BNO reads supported SafeTensors and GGUF files in place. **Starting fresh?** Choose **Set up for me** to review a recommended set. For quick drafts, you can also download the 683 MB SDXS model in Setup. It works best at 512 × 512 with one step and CFG 1. Use a standard matching base for LoRAs.
3. In **Create**, choose your checkpoint, write a prompt and generate. Open Queue for progress and cancellation. History saves the output and recipe locally. Use the same seed to compare changes.
4. To train, open **Train**, install or choose a trainer and select an ordinary folder with at least three pictures. Select repeats in the interface. For SD 1.5, **Setup → Prepare training files** downloads a verified 2.14 GB training base. Other configurations fetch uncached weights through the trainer and need several GB of storage. The CPU trainer is slow and memory intensive. Read the [training guide](docs/TRAINING.md) before a large job.

## Setup and updates

The studio checks GitHub Releases at launch if the last successful check was at least 24 hours ago. An open session also checks when the interval expires. A failed check leaves local work available and retries after an hour. Choose **Setup → Check now** for a manual check, or turn off **Check for updates daily**. From 0.3.0, **Update and restart** downloads the next stable build, verifies it and keeps a backup. Finish your jobs first. Keep the executable in a writable folder.

First setup tries Vulkan where available and falls back to CPU on supported x64 hosts. You can switch to CUDA in Setup. Existing engine selections stay intact. If an installation was interrupted, open **Queue → Retry**. You can also choose **Setup → Set up missing components**. If you moved a previously selected worker, choose its new path in Setup.

**Upgrading from 0.2.0 or earlier**  Download the new app once. Finish your jobs, close the old app, replace the executable and launch it under the same OS account. BNO upgrades its managed x64 CPU trainer in the background. Custom trainer paths stay selected. Keep the old folder if Setup shows an engine there, or use Setup to install a managed copy before removing it. Local settings, projects and library entries remain in the user data directory.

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

The default build produces the studio in `target/release`. To build a custom Rust training executable, use [the trainer build instructions](docs/TRAINING.md) and select the result in Setup. The Bash script is a maintainer build tool.

- [Update policy, downloads and checksums](docs/UPDATES.md)
- [Checks and performance](docs/VERIFICATION.md)
- [Renderer, models and refinement](docs/GENERATION.md)
- [Catalog behavior and recovery](docs/CATALOG.md)
- [Trainer build and limitations](docs/TRAINING.md)
- [Worker dependencies and redistribution](docs/trainer-licenses/README.md)
- [Open Sans credit](assets/OpenSans-NOTICE.txt) and [license](assets/OpenSans-LICENSE.txt)

Models are subject to separate terms. Review each source and creator's permissions before downloading, training or sharing. Only select executables from sources you trust.
