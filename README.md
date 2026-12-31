# Bop Not Slop

A Rust desktop studio for finding models, making images and training style LoRAs. **0.1.0 is an experimental preview.** Local generation and small training runs have been exercised on Linux CPU. Windows x64 has been cross compiled. Windows runtime, macOS and GPU behavior still need hardware testing.

![Discover with the Ice theme and an empty local library](docs/discover.png)

## Start here

If you have the portable build, extract the entire archive. Open **Bop Not Slop.exe** on Windows or **bop-not-slop** on Linux. Keep the trainer beside it. The Windows app uses the GUI subsystem and starts workers with the console hidden. No batch file, Python environment or local web server is required.

1. In **Setup**, choose a renderer. Vulkan is an option for AMD, Intel and NVIDIA. CUDA 12 requires a matching NVIDIA setup. CPU is a fallback for x64. The download is verified before use.
2. **Already have models?** Add your existing Forge folder in Library. The app reads supported SafeTensors and GGUF files in place. **Starting fresh?** Review the optional SDXS model card in Setup and download the 683 MB starter for quick drafts. It works best at 512 × 512 with one step and CFG 1. Use a standard matching base for LoRAs.
3. In **Create**, choose your checkpoint, write a prompt and generate. Open Queue for progress and cancellation. History saves the output and recipe locally. Use the same seed to compare changes.
4. To train, open **Train** and choose an ordinary folder with at least three pictures. Select repeats in the interface. For SD 1.5, **Setup → Prepare training files** downloads a verified 2.14 GB training base. Other configurations fetch uncached weights through the trainer and need several GB of storage. The bundled CPU trainer is slow and memory intensive. Read the [training guide](docs/TRAINING.md) before a large job.

## What's in the studio

| Workspace | Actions |
| --- | --- |
| Discover | Explore the galaxy, group by provider, arrange by date or switch to a list. Filter by checkpoint family, search by creator or tag, inspect versions and save favorites. |
| Library | Index files in place, open source links and use installed weights. Downloads check size, SHA-256 and SafeTensors structure. |
| Create | Control prompts, seed, size, sampler, schedule, LoRA strengths, trigger words and optional memory settings. Add an image or mask. Select face or hand detection and review the rectangles before refining. |
| Train | Inspect images and captions, set a trigger and repeats, see an estimated GPU memory budget, train a style adapter, resume from a weight checkpoint or export a Kohya dataset config. |
| History | Compare outputs, branch a run, restore prompts or models independently, undo a settings restore and export a PNG or JSON recipe. |
| Queue | Review timings and failures, stop a job or retry an interrupted run. One queued worker runs at a time. |
| Setup | Manage renderer and trainer paths, starter weights, session tokens and motion. Reveal the workspace folder to back it up. |

**Controls**  Drag the galaxy to turn it. Scroll to zoom and double click to reset the view. Use the arrow keys to select models, the slash key to search and Enter to search online. Drop model files onto the app, images onto Create or an image folder onto Train.

**Discovery**  Civitai and Civitai.red have in-app search and eligible downloads. Tensor.Art and TensorHub open provider search pages. Import files you have permission to use. The map displays at most 700 model points and a small number of labels. The list covers the full cached result set. Each online search requests the first 24 model matches for each chosen API and can include many versions.

**Privacy and recovery**  The app stores local paths, prompts, settings and job history in the user data folder. Back it up together with any referenced models. Credentials are session only. The portable JSON includes prompts and model filenames. Review it before sharing. It excludes full paths, keys, images and weights. Imports resolve local files only and never launch a job. Reattach image inputs and separate components when needed. Existing results survive a restart. Interrupted jobs wait for manual retry. Training checkpoints restore adapter weights and step count, without optimizer state.

## For developers

The desktop shell uses [eframe and egui 0.32.3](https://docs.rs/eframe/0.32.3/eframe/), a native OpenGL window and a procedural model map. A supervised [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1352-400a530) C++ worker performs generation. The separate Rust training worker uses [Plakat 7.21.0](https://github.com/vulogov/plakat/releases/tag/v7.21.0) and Candle. All model downloads are separate from the source tree.

Install Rust 1.95.0 and a native linker. Use a desktop with OpenGL and a display. Linux builds also need a compatible X11 or Wayland environment and a desktop portal for file dialogs. The verified Linux build host was Debian 13 x64.

```sh
cargo test --locked
cargo build --release --locked
```

The default build produces the studio in `target/release`. Open Setup to install the renderer. To build the additional Rust training executable, use [the trainer build instructions](docs/TRAINING.md). Place the result beside the studio or select it in Setup. The Bash script is a maintainer build tool.

- [Checks and performance](docs/VERIFICATION.md)
- [Renderer, models and refinement](docs/GENERATION.md)
- [Catalog behavior and recovery](docs/CATALOG.md)
- [Trainer build and limitations](docs/TRAINING.md)
- [Worker dependencies and redistribution](docs/trainer-licenses/README.md)
- [Open Sans credit](assets/OpenSans-NOTICE.txt) and [license](assets/OpenSans-LICENSE.txt)

Models are subject to separate terms. Review each source and creator's permissions before downloading, training or sharing. Only select executables from sources you trust.
