# Preview verification

These results are from a shared Debian 13 x64 environment with a four CPU quota and 16 GiB memory limit. Other compiles and inference jobs ran concurrently. Times can vary substantially. The test machine had no GPU available for native performance measurements.

## Version 0.4.0

On Linux x64 with Rust 1.95.0 and locked dependencies, 245 default tests passed (133 library and 112 desktop). Formatting, strict Clippy on Linux and the Windows GNU target, optimized builds and the desktop artifact and checksum checks passed. Runtime checks used Linux CPU. The Windows desktop and GPU backends still need hardware testing.

* A first launch in an isolated workspace installed the pinned renderer and trainer, then reopened with both retained. Separate tests verified all four detector downloads, detection on a local portrait, and real ONNX person segmentation.
* Two consecutive passes on a 256 × 256 portrait applied a person silhouette with custom initial noise and a Canny ControlNet window, followed by a face pass with higher resolution detection and a separate 192 × 192 crop. The result differed from the input and every pixel outside both saved masks stayed identical. A separate test rendered a fresh image before face refinement and preserved the original. These checks exercise the pinned SD 1.5 CPU engine. They do not establish visual quality, identical output to Forge or compatibility with every detector or checkpoint.
* Tests covered migration of a single detail pass, validation, mask sorting and resizing, class selection, clipping, blur, prompt routing, separate tabs, folder scans, and the destination of retried downloads. Desktop and compact headless captures exercised scrolling through open ADetailer and inpainting controls. Linux CPU runs also covered interrupting a batch after a draft and reopening a queued result.
* A headless Queue test recovered a 0.3.1 failure, clicked each retry option, checked the saved settings and verified that the remaining LoRAs still require any applicable approval. Additional tests covered long paths, muted slots, persisted errors, mismatched dimensions and duplicate names.
* The pinned CPU renderer at `400a530` reproduced the zero match error with a mismatched adapter. It also rejected a synthetic Kohya `adaln_modulation_cross_attn` pair targeting the published Nova Anime AM v9 layout. Through BNO’s updated staging path, it reported both tensors applied and the source file stayed byte identical. This used sparse checkpoint fixtures with real tensor headers. It verifies layer matching only.
* Separate local integration tests with full weights passed for SD 1.5 with a matching LoRA and masked edit, plus SDXS generation, two variations and reopening the saved result.
* Two SDXL SafeTensors adapters identified SDXL and reproduced the rejection against the Nova Anime AM v9 header fixture. Two full CPU renders with a SHA-256 verified Nova Anime XL Illustrious v19 checkpoint used identical settings (256 × 256, Euler, seed 218, 2 steps). The engine reported applying weights from both adapters and the combined result differed from the baseline. Visual quality was outside this test. No user weights accompany these tests.
* The managed CPU worker sent three 32 × 32 drafts during a three-step 256 × 256 render and matched the CLI final pixels. The same worker also ran with previews off. A separate CLI test received a draft in Create, interrupted a batch and confirmed that no unfinished image remained. The SD 1.5 face detail pass produced a changed result with the outside corner preserved.
* Interface checks covered switching from Anima to a related XL base, keeping the LoRA stack, queuing a detector from ADetailer, opening the Uninstall confirmation, batch seed ordering, canceling the remaining batch and keeping unrelated jobs. An isolated Linux trash test verified that the neighboring file stayed intact.

## Version 0.3.1

On Linux x64 with Rust 1.95.0, all 215 default release tests passed. Formatting, strict Linux and Windows GNU target Clippy, both optimized builds, desktop artifact verification and the two-entry checksum check passed. The Windows build is unsigned and cross compiled. The Windows Recycle Bin and GPU rendering still need hardware testing.

- The pinned CPU engine reproduced the missing encoder error with the published Nova Anime AM v7 and v9 tensor headers. A full v9 render with the official Qwen files succeeded. A separate test through BNO loaded those files automatically and verified a nonuniform 256 × 256 result. Neither run used LoRAs. Run the optional `render_anima_with_automatic_files` test with `BOP_SD_CLI` and `BNO_ANIMA` pointing to the executable and split checkpoint. Place the official companion files beside the checkpoint.
- The release tests exercised Library card actions, changed files, queued jobs, failed moves, listing removal and reopening, SHA-256 verification, readable names, duplicate titles, legacy paths and interrupted transfers. An isolated Linux desktop trash test verified the moved file contents and its untouched neighbor.
- Optional release checks passed for first launch and offline reopening, a live catalog LoRA download, an SDXS render with two variations and reopening the saved result, and 28 headless screens at two sizes.

## Version 0.3.0

The release build passed formatting, strict Clippy and 200 default release tests with the locked Rust 1.95.0 toolchain. Eight optional checks covered first launch and offline reopening with verified components, live recommendations, four catalog feeds, Tensor version details, a live search, installing a small LoRA, rendering an original with two variations on CPU and capturing the interface at two sizes. The x64 Linux executable and Windows GUI executable passed the artifact checks and the two-entry SHA-256 manifest matched both files. Windows was cross compiled and is unsigned. Native Windows and GPU behavior remain unverified.

### Development checks leading up to 0.3.0

### Starter choices and Variations

Local Linux x64 checks with Rust 1.95.0 and the locked dependencies passed 200 tests each in debug and release mode. The default runs omitted 37 optional tests. Strict all-target Clippy, formatting, the Windows GNU x64 release target check and whitespace checks passed. No installer or public update was produced.

- The compact Welcome test opened the recommendation card and went back without starting a download. Simulated installation tests covered the chosen directory, changes made during download, stale replies and canceling the dependent LoRA after a base failure.
- A headless interaction test selected prompt text in Create, opened Variations, checked for a blank replacement field, pasted two lines and queued two recipes. Other tests covered Unicode, repeated phrases, independent locks, time estimates, tag-preserving search expansion, provider version grouping and deliberate cross-family trials.
- Seven optional checks ran separately. The live feeds and Tensor version checks passed. A live search for dragon reached all four platforms. The setup metadata check found a matching model and LoRA for each of the three goals on SD 1.5 and SDXL. A real small LoRA was downloaded into a temporary workspace through Queue. A local CPU run rendered an original SDXS image and two variants, then reopened the saved group. Headless UI capture produced 28 screens across 900 × 620 and 1360 × 850.
- The recommendation test verified live catalog eligibility and metadata. The complete multi-gigabyte starter pairs were not downloaded or rendered. The Windows check was a cross compile check. Native Windows interaction, GPU behavior and native dialog recovery remain unverified in this pass.

### First use and recovery pass

On Debian x64 with Rust 1.95.0 and the locked dependency graph, the default and optimized suites each passed 188 tests. The 36 optional tests are excluded from that count. Formatting, strict all-target Clippy, a local Linux release build and a Windows GNU x64 release target check passed. A temporary source tree including the new Rust files passed the default tests with cached dependencies. No package was published.

- Tests check a simulated released checkpoint against the selected file, reject an impostor and stale results, and hide Character reference for ordinary SDXL. There are no enabled checkpoint hashes in this build. The earlier pilot below describes a prototype.
- Additional cases include damaged index recovery, partial folder imports, missing selected files, retry after a revoked LoRA pairing, update guards during saves, local base copy progress, concurrent lossless exports and first selection of SD 1.5.
- Eight optional checks passed separately. They covered public feed listings and previews from all four sources, Tensor metadata, live dragon search, a real small LoRA through the queue, the GitHub update endpoint, cached training layouts, frame timing and screenshot capture. The capture waits for the asynchronous speed test invitation before rendering that fixture. The two sizes, 900 × 620 and 1360 × 850, produced 24 images.
- Native Linux desktop use confirmed selection of a suggested model folder, manual folder drop, search on pause, filter extraction, actual generation with SDXS and SD 1.5 with a LoRA, history branches, restart and lossless WebP export. Both exported WebPs had zero different pixels from their source PNGs. The repeated SDXS branch produced a byte identical PNG. The system picker did not open in this environment. Drag and drop and Save to Pictures were used instead.
- This pass checked the low space warning without starting training. A real Windows upgrade and restart, native picker behavior, GPU execution, and full training on a selected local base still need separate runs. CPU render times from a shared host are not hardware recommendations.

### Earlier development checks

The pinned Rust 1.95.0 Linux suite passed 181 default tests, with 36 opt-in tests excluded from the default run. Formatting, Clippy with warnings denied and the Windows x64 GNU release profile type check passed. The headless UI check rendered the optional welcome card and long prompts at 900 × 620 and 1360 × 850. The interaction tests covered Skip, dragging both sidebars, unknown and related LoRA selection, session-specific pairing choices and importing a mixed folder without leaving Create.

The separate Linux first launch check installed the renderer automatically, requested the trainer separately and verified both paths after reopening. The live update download check fetched the published Linux app and verified its SHA-256 in temporary storage without launching it. Local fixtures tested cancellation, corrupt downloads, rollback on launch failure and launching a replacement Linux executable. A real update from one Windows client to another still needs testing. These checks did not publish a release.

Additional checks covered existing workspaces, reopening Welcome, search timing, pending results and filter chips. The headless UI check also rendered the speed test invitation and search filters at both sizes. A separate live search for `dragon` returned 53 visible results with no errors from the four providers. Tensor.Art and TensorHub results cover current recommendations. A Linux CPU test rendered six temporary SDXS drafts and verified cleanup. Native Windows execution and GPU performance remain untested.

### Local training base selection

- The Train screen followed a local Create checkpoint at both tested sizes. Automated tests covered pinning a base, changing Create after queuing, selecting a separate comparison model, restoring a standard choice and reading preexisting jobs. Tests rejected missing or malformed files, an adapter used as a base, changed file metadata, conflicting prediction types, mismatched resume records and a legacy worker.
- [Offline component checks](TRAINING.md#local-component-verification) matched 1,130 SD 1.5 and 2,641 SDXL names and shapes to the referenced component headers. All 1,130 SD 1.5 payloads matched a real local file byte for byte. The run digest matched an independent SHA-256 calculation.
- A 6.94 GB sparse fixture with the Animagine XL 4.0 Opt layout and synthetic values checked attention order, projection transposition, both tokenizers, the alternate VAE path and cleanup. This verified file preparation only. Real SDXL weight conversion, SD 2.1 single file conversion, end to end training with the new selection, GPU execution and native Windows use remain unverified.

### Second launch and character pilot

- Six overlapping Linux launches with a held workspace lock exited successfully. Unit tests checked lock ownership through shutdown, compatibility with the earlier lock and handling of genuine filesystem errors. Windows x64 GNU type checking passed. Restoring a minimized window, flashing the taskbar and opening native file dialogs still need a Windows runtime test.
- The egui tests covered opening and clearing the optional reference, switching checkpoints, stale dialog responses, a pending download and selecting a completed adapter. Other tests checked invalid projections, incompatible settings and the omission of private paths from recipes. The renderer validated graphs with and without character guidance, and with a LoRA. The mixed LoRA and character graph was syntax checked only.
- A small CPU pilot used eight synthetic training crops, one reserved view from the same sheet and SD 1.5 at 128 pixels. Sixteen updates took 192.9 seconds including setup. Peak worker RSS was 4.88 GiB. The exported rank 4 adapter loaded all 384 tensors in three separate comparisons. The repeated baseline reproduced identical PNG bytes. The adapter missed the defining character traits in all three scenes.
- Both SDXL profiles passed the native renderer preflight with Animagine XL 4.0 Opt and Classic SDXL ViT-H. Swapping adapter and checkpoint files failed validation. The original view 09 projection agreed with the renderer within 0.000001 maximum absolute difference. The eight-view fit moved a reserved drawing's projected tokens closer to the training mean. This measure cannot establish visual likeness. The weights were fetched and verified separately for the lab. The new in-app download control has been tested with simulated queue results.
- A separate CPU trial generated three SDXL PNGs with the same prompt, seed 24821, DPM++ 2M, AYS, guidance 5.5, eight steps and 512 × 512 output. The text control took 254.67 s, a single reference took 242.98 s and the fitted reference took 292.65 s. Both references used strength 0.75. The text control had severe face distortion. The references gave clearer portraits but lost the character’s white forelock. One seed at reduced settings with concurrent CPU work cannot establish a speed or quality advantage.

For opt-in verification, set `BNO_SD_CLI` to the pinned engine and run `cargo test --locked --lib check_character_script -- --ignored`. Supply local `BNO_CHECKPOINT`, `BNO_ADAPTER` and `BNO_PROFILE` paths for `local_character_preflight`. The separate `local_character_render` test also needs `BNO_PROMPT`, `BNO_SIDE`, `BNO_STEPS`, `BNO_REF_STRENGTH` and a new `BNO_OUTPUT` PNG path. Unset `BNO_PROFILE` to run the same graph without reference guidance.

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
