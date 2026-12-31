# Preview verification

These results are from a shared Debian 13 x64 environment with a four CPU quota and 16 GiB memory limit. Other compiles and inference jobs ran concurrently. Times can vary substantially. The test machine had no GPU available for native performance measurements.

## 0.2.0 release

Using Rust 1.95.0, the Linux default suite passed 133 tests. Formatting and Clippy with warnings denied passed. The headless desktop check rendered the seven workspaces and a training review at 1360 × 850 and 900 × 620. These tests do not measure native Windows display behavior.

- **Export** opened the format menu for both Create and History. With [image 0.25.10](https://docs.rs/image/0.25.10/image/), PNG, lossless WebP, TIFF and BMP exports round tripped an RGBA image byte for byte after decoding. The files omitted the embedded test prompt. JPEG quality settings changed the output and fully transparent pixels became white. Rejected exports left existing files intact.
- **Upgrade** loaded an earlier workspace format, preserved the prompt, favorites and training settings, and scheduled one v2 upgrade for a managed 0.1.1 trainer. The corresponding test with a custom path scheduled no trainer replacement.
- **First setup** downloaded the published renderer and trainer on Linux, verified the v2 worker and reopened with the same paths and no duplicate install jobs. Both compressed worker downloads and the [corresponding source](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/v0.2.0/trainer-source.tar.gz) matched local SHA-256 checksums. The Windows build was cross compiled. It still needs a native runtime check.

## 0.2.0 development checks with trainer v2

Local Linux checks used Rust 1.95.0 with locked dependencies. The v2 CPU tests explicitly selected the development worker. These tests preceded the 0.2.0 release builds.

| Check | Observation |
| --- | --- |
| Desktop | Both default and optimized profiles passed 128 tests with 27 opt-in cases excluded from each default run. Formatting, Clippy with warnings denied, and an optimized all-target check for Windows GNU x64 passed. |
| Window | Headless tests exercised drag, double click, window commands, resize and navigation hit targets. Rendered seven workspaces at 1360 × 850 and 900 × 620, plus a synthetic training project with checkpoint comparisons and a live catalog with 79 listings at both sizes. No native Windows session was available. |
| Catalog | Live requests loaded Civitai, Civitai.red, Tensor.Art and TensorHub with a cover from each. This samples the provider routes and cannot guarantee every historical URL. |
| Captions and settings | The local SmolVLM CPU engine produced a description. An opt-in BNO PNG export and import preserved the original pixels and recovered a Unicode prompt. |
| Rendering | Linux CPU runs covered a four step SD 1.5 LCM preview, a 128 to 192 pixel high resolution pass, ControlNet with a prepared Canny guide, automatic face refinement and ESRGAN enlargement from 128 to 512 pixels. A separate two region test preserved every pixel between the two boxes. |
| Training and resume | The three step SD 1.5 run used a 192 pixel budget, aspect buckets, masks and rank 4. On resume from step two, v2 restored FP32 weights and AdamW moments, reused all three latents and both prompt embeddings and matched all 384 final tensors byte for byte. All 128 up projections had nonzero updates. |
| Training and rendering | A separate three step run at 128 pixels took 98.43 s with stock Candle and 51.43 s with selective gradients. The new LoRA changed the fixed seed render and protected pixels survived a masked edit. Worker build settings and host load differed. See [worker measurements and limits](ENGINE.md#evidence-and-limits). |

These small tests check behavior. They do not predict gains on a particular PC or establish image quality. GPU execution, Windows runtime, SDXL and SD 2.1 training remain unverified.

## Earlier 0.2.0 development checks

At the time of these earlier tests the public download and trainer pins were at 0.1.1. These are results from local development builds using Rust 1.95.0. The optimized CPU training test selected a locally compiled worker explicitly.

| Check | Observation |
| --- | --- |
| Default suite | 100 tests passed on Linux in both the default and optimized profiles. Another 23 opt-in tests are excluded from each default run. Formatting and Clippy with warnings denied passed. The Windows GNU x64 target passed a locked, optimized check of all targets. |
| Screens | Headless egui rendering produced all seven workspaces at 1360 × 850 and 900 × 620. Setup starts with 15 independently collapsed sections. |
| Frame preparation | With 10,000 synthetic records and 100 warm frames, Grid took 1.16 ms at the median and 1.77 ms at p95. Galaxy took 1.41 and 1.89 ms. List took 0.46 and 0.67 ms. These measure CPU work through tessellation and exclude GPU presentation, process startup and model loading. |
| Motion | The atom requested frames independently of pointer events and background jobs. Galaxy tests covered a grab, a flick, inertial decay, a pause and reduced motion. Simulated 30 to 144 Hz updates produced consistent travel. No Windows display was available to measure actual frame pacing. |
| Memory controls | A Linux CPU SDXS render accepted a 4 GiB buffer budget, tiled VAE and split guidance. The patched Plakat worker accepted explicit CPU selection and returned a structurally valid one step SD 1.5 LoRA. GPU memory savings have not been measured. |
| Discover | All four live provider feeds and a cover from each passed. Both Tensor sites exposed version file hashes. A 9,547,795 byte Civitai LoRA passed the real download queue, library reopen and repeat selection in Create with one adapter in the stack. Screen tests rendered a populated grid and details from the cache. |
| Local captioning | WD14 and ONNX Runtime 1.22.0 produced 25 general tags on one test image. This checks model loading and inference. Caption accuracy needs human review. |
| Image generation | On Linux CPU, two 256 × 256 SDXS renders matched the CLI pixel for pixel. The first worker run took 6.36 s versus 4.96 s for CLI. The repeat took 3.91 s versus 5.85 s. Cancellation stopped the worker. The Live Canvas preview left no saved output and a queued final render reopened successfully. |
| Training | The local optimized worker completed the three image SD 1.5 test in 69.77 s including setup and output verification. The early development worker took 324.83 s on the same fixture. Both runs shared CPU time with other tasks. |
| LoRA use | The renderer applied all 384 LoRA tensors from the new final export. Same-seed output changed and the masked edit preserved protected pixels. The comparison test took 31.93 s. |

No Windows runtime, GPU training, SDXL training or SD 2.1 training result is implied. The small comparison runs measure behavior on this host. They cannot establish improvements to visual quality or general performance across hardware.

## 0.1.1 setup and updates

The Linux and Windows x64 release builds completed. The Windows binary uses the GUI subsystem. The two public Windows links returned files identical to the local build. The hosted Windows trainer download matched its expected hash. Windows execution and driver behavior still require native testing.

All 44 default release tests passed. Formatting and Clippy with warnings denied passed. Offscreen rendering covered seven pages at both sizes. Separate live Linux checks downloaded and probed the renderer, started the trainer, reused the installed trainer and completed the first run queue in a fresh profile. Reopening the same profile preserved both paths and scheduled no duplicate installation. The live setup test took 16.68 seconds on this connection. This measures installation, not window startup.

Run the following opt-in checks on a supported x64 host with internet access. The setup tests download and run the workers. The last command needs a published release.

```sh
cargo test --locked --release --lib live_render_setup -- --ignored --nocapture
cargo test --locked --release --lib live_trainer -- --ignored --nocapture
cargo test --locked --release --bin bop-not-slop live_first_run -- --ignored --nocapture
cargo test --locked --release --lib live_update_endpoint -- --ignored --nocapture
```

## 0.1.0 baseline

| Check | Observation |
| --- | --- |
| Release builds | Rust 1.95.0, Linux x64 and Windows x64 GNU. Cross linker LLVM MinGW 20261215. The Windows PE subsystem is Windows GUI. |
| Offline checks | 37 default tests passed in release mode. Additional tests that require external assets, timing or network access ran separately. Formatting and Clippy with warnings denied passed. |
| UI | The real egui meshes were rendered offscreen at 1360 × 850 and 900 × 620 for all seven pages. The network search view was also rendered with live Civitai metadata and previews off. |
| Local filtering | With 10,000 synthetic entries, first search including lazy normalization took 3.55 ms. Warm median 0.41 ms and p95 1.30 ms. |
| Frame construction | 10,000 synthetic entries, 100 warm CPU frames at 1360 × 850. Map median 1.60 ms and p95 2.57 ms. List median 0.95 ms and p95 1.08 ms. Timed through egui tessellation, excluding display and GPU presentation. |
| Discovery | Real Civitai and Civitai.red queries returned model versions. A 9,547,795 byte public LoRA passed SHA-256 and SafeTensors validation and local indexing. Interrupted transfers were tested with controlled inputs. |
| Rendering | Linux CPU launcher downloaded, verified and ran. An SDXS Q8 one-step 256 × 256 job using two CPU threads took 4.37 seconds through the queue with local weights. The test reopened the index, history and nonuniform output after restart. |
| LoRA and masks | A standard SD 1.5 LoRA changed a fixed-seed image. In a separate test the adapter trained here loaded into the renderer. A masked edit preserved every protected pixel. Face detection found a face in a portrait and returned zero for a landscape. Both optional detector downloads were verified. |
| Training | SD 1.5 at 128 × 128, rank 4, three images and three optimizer steps took 324.83 seconds on the development CPU worker. Peak observed RSS was about 9.15 GiB. The worker generated two intermediate checkpoints and a valid 1,649,848 byte adapter. This verifies file interoperability. Three steps cannot establish style accuracy or final image quality. |

## Reproduce

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release
```

For the render and restart test, set `BOP_SD_CLI` to an absolute path to the supported renderer and `BOP_SDXS` to an absolute path to the SDXS Q8 GGUF. Run `cargo test --release --locked --bin bop-not-slop studio_queues -- --ignored --nocapture`. See the [catalog](CATALOG.md), [generation](GENERATION.md) and [training](TRAINING.md) notes for the other opt-in tests. Those tests can download large files. Review their license and network requirements first.

## Performance decisions

- [ComfyUI model management](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy/model_management.py) and [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/f8fb54273a50e328c92b93cf3e62aa5c7e2b9f71) informed the separate compute process and single active queue. Releasing a worker returns memory on exit. The cost is reloading the model for every job.
- [Diffusers memory guidance](https://github.com/huggingface/diffusers/blob/a3159a156ea2e7de15ec981de18517ead8ba8a36/docs/source/en/optimization/memory.md) documents offload and tiling tradeoffs. The app leaves approximate sampling caches off by default. Compare details at a fixed seed before enabling an approximation for a project.
- [Kohya dataset settings](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/docs/config_README-en.md) keep repeats separate from file paths. The Rust trainer stages each input once per job, caches distinct text conditioning and reuses latents across repeats.
- [ADetailer Neo](https://github.com/Haoming02/ADetailer-Neo) and [State Manager Neo](https://github.com/eduardoabreu81/sd-webui-state-manager-neo) informed region review and selective restore. These are independent implementations. The app does not run Python extensions.

## Limits

There is no matched speed or quality comparison against Forge or Kohya yet. CPU training is experimental and slow. The managed training executable uses a development profile with optimizations for key numerical dependencies. Its peak memory can exceed the displayed GPU estimate. Native display startup, user interaction on Windows, the GPU paths, SDXL end to end, positive hand detection and online resume after a real provider disconnect all need further testing. A separate portable recipe only restores available indexed weights and supported settings. Compare any model found by filename manually when no content hash is available.
