# Train a LoRA

Open **Train** and choose an ordinary folder containing at least three PNG, JPEG or WebP files. Keep the images directly inside the folder. A name like `Cloud studies` works. The original directory stays untouched. The app reads image dimensions and matching UTF-8 `.txt` files, skips subfolders and links, and warns about unreadable images, crops or missing captions.

In 0.3.0, selecting a local training base displays the temporary disk space for a private copy against the available space in the workspace. Allow additional space for saved checkpoints and samples. Use **Check again** after reconnecting a drive or freeing space. Queue reports the copy size and progress before training steps begin.

## Pick a goal

Each goal uses the same attention LoRA trainer. The choice changes the initial trigger, suggestions, settings and test prompt. A custom trigger stays in place.

| Goal | Keep consistent | Describe in captions | Balanced rank, repeats, learning rate |
| --- | --- | --- | --- |
| Character | Identity, such as the same eyes and hair | Pose, outfit, lighting and setting | 16, 8, 0.0001 |
| Style | Brushwork, palette or linework | Subjects, composition and scene | 16, 10, 0.00015 |
| Object | A particular shape, material or detail | Angle, background and surrounding items | 8, 10, 0.0001 |
| Concept | The effect or relationship | Varying subjects, framing and surroundings | 16, 12, 0.00008 |

**Quick** reduces resolution, uses half the balanced rank and makes two passes. **Balanced** starts at 512 pixels. **Thorough** doubles rank, reduces the learning rate by 20 percent and uses 768 pixels on SDXL. These are starting points. **Custom** preserves manual choices.

## Review the dataset

Choose **Analyze** to look for near duplicates, low detail, possible crop loss and limited caption variety. Open **Report** to inspect the findings. A similar pose or a flat background can be intentional. The report leaves every image in place.

In **Setup → Captioning**, review the terms for the optional local engines. Use **WD14** for tags, **Detailed** for a SmolVLM description, or **Hybrid** for both. **Suggest** processes the selection or all visible images, skipping exclusions. **Accept missing** fills blank captions. Review generated details and edit as needed. See [caption modes, tag rules and filters](CAPTIONING.md).

Filters narrow the review grid. To leave an image out of training, explicitly exclude it. BNO saves edits, approvals, exclusions and focal points with the project for that folder. Original images and text files stay intact. The exported Kohya config references the originals.

## Image preparation

The [v2 worker](ENGINE.md) is the default for Windows x64 and Linux glibc x64. If the options are disabled after upgrading, check Queue or install the BNO v2 CPU trainer under **Setup → Training**. The v2 build instructions are below. Open **Image preparation** in Train.

- **Keep aspect ratios** chooses a nearby shape within the selected pixel budget. Check the crop preview and adjust the focus point if an edge contains important detail.
- **Focus on subject** gives the trainer a loss mask. It uses transparency or a plain background when possible. For complex scenes it falls back to soft emphasis around your focal point. Check the focus on each image.
- **Reuse image and text encodings** starts enabled for v2. Matching data in `runs/.encodings-v2` saves work across runs. Keep this cache private and retain it when resuming. See [cache validity and storage](ENGINE.md#caching-and-recovery).

## Choose the training base

Local checkpoint selection is available in 0.3.0. Earlier versions use standard weights for the selected family.

Open **Train → Training base**. The name shown here identifies the weights the trainer will use.

- **Create** follows the current supported checkpoint until you pin a different choice. This is the default for new projects. Without a selection in Create, a new project starts with a standard base.
- **Choose file** opens a local SafeTensors checkpoint. Selecting an indexed file in the list also pins it to this project.
- **Standard** uses the trainer's usual weights for SD 1.5, SD 2.1 or SDXL. Existing projects keep their previous standard selection. Select **Create** from the menu to follow the current model.

A local base requires the BNO v2 trainer and one complete, original layout `.safetensors` file with the UNet, VAE and text encoder weights. SDXL needs both text encoders. The supported storage formats are FP16, BF16 and FP32. Separate VAE overrides from Create apply only to generation. Use standard SD 1.5 or SDXL noise prediction, or SD 2.1 velocity prediction. Check the model card before starting. BNO checks declared prediction types and component shapes, but missing metadata can leave the training objective ambiguous. Avoid distilled, accelerated, inpainting and refiner variants. LoRAs, GGUF, pickle files and incomplete checkpoints cannot serve as local training bases.

The trainer prepares a private copy in the run folder. Allow roughly the size of the checkpoint in temporary free space, plus room for training data and outputs. The app removes the copy when the worker exits normally or is canceled. A crash can leave a `.local-base-*` folder in the affected run. The first use may download a verified [CLIP L tokenizer](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) and, for SDXL, a [CLIP G tokenizer](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/tree/743c27bd53dfe508a0ade0f50698f99b39d03bec). Each is about 2.2 MB. Review the checkpoint and tokenizer terms first.

Each queued job keeps its choice. BNO checks the indexed file size and modification time when available, computes SHA-256 during preparation and compares any known file digest. If the selected file fails validation, the job stops. Reconnect the drive or choose the file again. New runs record the local digest or standard family in `training-base.txt`. Keep that file with the run for resume checks. Older runs without this record still use the worker's usual checks.

## Compare checkpoints

In **Checkpoint samples**, enable **Render after training** and choose a compatible installed checkpoint. Comparison images default to the selected local training base. Choosing a different checkpoint here changes only the renders. BNO queues them after the trainer finishes. Each saved step and the final LoRA get the same test scene, seed and strength. The final LoRA gets a second scene for the chosen goal. Open results in History to compare. A warning about a close visual match to a training image is a reason to inspect the sample. This similarity check cannot establish overfitting and will never stop a run.

## Run training

1. Check the filename or standard family in **Training base**. Review the source and licensing information before starting.
2. Enter a short trigger such as `in cloudglass style`. With **Use per-image captions** enabled on the managed Bop trainer, `sky.jpg` can use `sky.txt`. The trigger comes first and is added only if the caption does not already begin with it. Missing or unusable captions fall back to the trigger. Without that option the entire set shares the trigger.
3. Check the crop and step count. Preparation applies image orientation, crops around your chosen focal point, composites transparency on white and resizes with Lanczos. Wide subjects may lose important details at the edges. Select a thumbnail to move the crop or exclude an image. BNO reuses prepared images when the source content, crop and resolution match. These local copies remain under <code>runs/.prepared-v1</code> and can be cleared while BNO is closed. The worker sees one staged copy per image. The app removes these temporary files after completion or cancellation. A hard crash can leave temporary files under the local run directory.
4. Choose repeats. For example, nine images and ten repeats give 90 optimizer steps. A higher count can overfit. A larger rank adds capacity and costs memory. The displayed memory budget is a rough estimate and does not measure device allocations. Start small if memory is tight.
5. Start training. Preliminary steps load the base, encode prompts and images, then prepare the trainable UNet. The progress counter tracks completed optimizer steps. At completion the app checks the Kohya adapter structure, tensor sizes, rank, alpha, finite values and nonzero updates before adding it to the library. Use it with the matching generation family and trigger.
6. Open **Test or resume LoRA** to load a checkpoint into Create or continue training. Compare intermediate `style-sd15-stepN.safetensors` or equivalent files in the run directory. Try a fixed prompt, seed, size and sampler at each checkpoint. The last step can be worse than an earlier one. To resume, choose a numbered checkpoint with the same base and rank. Preserve the data, order and conditioning. Set total steps higher than the checkpoint's step. Keep the numbered checkpoint and its matching `.bnostate` file together. The v2 worker checks the pair and restores the optimizer and training state. A mismatched pair fails validation. With v1 or a standalone checkpoint, the worker restores the adapter and step number and restarts AdamW with a warmup. This can change the result.

**Starting point for SDXL**. The [upstream watercolour experiment](https://github.com/vulogov/plakat/blob/a7c8622dda893a3ce406f8ea1f951c658cc7fb13/corpus/style_train.sh) used 512 px, rank 16, a learning rate of 0.00015 and 90 steps. Adjust to your dataset. The 128 px setting is useful for pipeline tests and loses fine detail. CPU jobs can take a long time. The app never moves a dataset to a hosted trainer.

## Preparing SD 1.5

For SD 1.5, the optional **Prepare training files** action in Setup downloads the pinned tokenizer, VAE, text encoder and UNet used in the Linux test. Review the linked terms first. The app checks the size and SHA-256 of all four files and stores them under `training-base` in its own data directory. Its queue supports cancellation and retry using HTTP ranges for these components. A failed hash check keeps the partial file out of service. Rerunning setup verifies completed components again. If you already have these weights in a shared Hugging Face cache, you can skip this action to avoid another copy.

Once complete, the app directs standard SD 1.5 training jobs to this cache through `PLAKAT_CACHE_DIR`. The user's global Hugging Face settings and files remain untouched. Standard SDXL and SD 2.1 continue to use the trainer's normal Hub client. A local checkpoint takes precedence over this prepared cache.

## Standard weight sources and privacy

| Family | Upstream weights |
| --- | --- |
| SD 1.5 | [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| SD 2.1 | [SD 2.1 mirror](https://huggingface.co/nlightcho/stable-diffusion-2-1) |
| SDXL | [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [FP16 VAE fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) on GPU |

Without a prepared cache, the local worker uses [Plakat's Hugging Face aliases](https://github.com/vulogov/plakat/blob/a7c8622dda893a3ce406f8ea1f951c658cc7fb13/src/hf/mod.rs), including a fallback [CLIP tokenizer](https://huggingface.co/openai/clip-vit-large-patch14). It retrieves uncached components on first use. Reserve several GB of disk space for the selected base and extra space for the image cache and checkpoints. Upstream resolves current Hugging Face revisions. Model weights are separate from the pinned worker source and release checksums. Do not share private logs. The trainer receives the trigger and paths as local process arguments.

**Export dataset.toml** creates a dataset config for [Kohya sd-scripts](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/docs/config_README-en.md). It records the original folder path, `num_repeats`, `caption_extension`, resolution and a trigger as `class_tokens`. That tool uses the trigger only if the caption file is absent and may use different image preprocessing. Exporting the config does not invoke Python.

## Local component verification

The adapter in [checkpoint.rs](../src/training/checkpoint.rs) targets the [pinned Plakat loader](https://github.com/vulogov/plakat/blob/a7c8622dda893a3ce406f8ea1f951c658cc7fb13/src/pipelines/sd_core.rs) and hf-hub 0.4.3. It scopes `PLAKAT_CACHE_DIR` to one child, splits combined OpenCLIP attention projections, transposes the CLIP G text projection and supplies the file's own VAE even at the SDXL GPU lookup path. Check that the embedded VAE supports the chosen precision before GPU use. No global Hub files are replaced.

[Layout signatures](../src/training/checkpoint/layout.rs) use SHA-256 of UTF-8 lines sorted by tensor name. Each line contains the name, a colon, decimal dimensions separated by commas and a final LF. Exclude the unused CLIP position IDs and normalize VAE attention names to the linear projection names. Component references are [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14), [SD 2.1](https://huggingface.co/nlightcho/stable-diffusion-2-1/tree/68d62ebd0e6d2cb9792299c284651a4b7c29f56e) and [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b). These signatures identify structural compatibility. The full local file hash identifies the weights.

The optional offline checks use `cargo test --locked --offline --lib TEST_NAME -- --ignored`. Supply only approved local fixtures. These tests prepare files without starting a trainer.

- `published_layouts` reads raw SafeTensors header JSON files from `BNO_LAYOUTS`. Use `anim.json` from [Animagine XL 4.0 Opt](https://huggingface.co/cagliostrolab/animagine-xl-4.0/tree/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96), `v15.json` from the SD 1.5 single file, and the reference components as `{sdxl,sd15}-{unet,vae,text_encoder}.json` plus `sdxl-text_encoder_2.json`.
- `real_sd15_component_bytes` needs `BNO_SINGLE_FILE` for the complete SD 1.5 file, `BNO_TOKENIZER` for the pinned CLIP L JSON and at least 2.2 GB of scratch space.
- `synthetic_sdxl_snapshot` uses a sparse file on Unix, `BNO_TOKENIZER`, `BNO_LAYOUTS/anim.json` and the pinned CLIP G JSON as `BNO_LAYOUTS/bigg.json`. Allow 7 GB of temporary space.

## Native engine and build

The separate Rust worker is based on [Plakat 7.21.0](https://github.com/vulogov/plakat/releases/tag/v7.21.0) and Candle 0.10.2. The studio downloads the verified v2 CPU trainer on supported x64 systems on first use. The following table covers published builds and developer options.

| Worker | What to expect |
| --- | --- |
| Managed x64 CPU | Uses FP32 for training. The original Plakat 7.21.0 CPU build failed with unsupported BF16 matrix multiplication on Linux. |
| Optional Linux x64 CUDA download | Requires NVIDIA hardware with BF16 support and compatible CUDA 12.4 libraries. Only shared trigger conditioning is available in the upstream build. |
| Optional Apple Silicon Metal download | Requires a compatible Metal environment. Only shared trigger conditioning is available in the upstream build. |
| Patched CUDA or Metal build | Build v2 with the corresponding feature for per-image captions. CUDA also offers experimental FP32. Neither GPU path has been validated on hardware here. |

The installer verifies exact release size and SHA-256 and extracts only the executable. Original upstream CPU downloads are unavailable in the UI because of the BF16 failure. The previous v1 worker reuses VAE latents and prompt embeddings within a run. It encodes the dataset again after an interruption. The [v2 changes](ENGINE.md) include a persistent cache, trainable attention fixes, selective CPU gradients and optimizer recovery.

For maintainers, [build-trainer.sh](../scripts/build-trainer.sh) checks the exact source archive, applies the [Plakat patch](../scripts/plakat-7.21.0.patch) and [v2 module](../scripts/worker/studio.rs), and builds with the upstream Cargo lockfile and optional features disabled by default. It requires Bash, Git, curl, tar, a C/C++ compiler and Rust 1.95.0. The target defaults to the Rust host. For Windows, use a developer environment with the appropriate SDK. CUDA also requires its toolkit and libraries. The script writes the worker to `dist/`. Keep the [worker notices and corresponding source](trainer-licenses/README.md) alongside distributions.

```sh
bash scripts/build-trainer.sh cpu
bash scripts/build-trainer.sh cuda x86_64-pc-windows-msvc
bash scripts/build-trainer.sh metal aarch64-apple-darwin
```

Run only the build appropriate to the target. To reproduce the development profile with optimized FP32 matrix multiplication, set `BOP_TRAINER_PROFILE=development`.

## Checks

`cargo test --locked --lib training` covers staging, cancellation before preparation, caption fallback, repeat calculation, TOML export, safe file handling, resume validation, memory estimates, progress and malformed outputs.

The opt-in installer check downloads the pinned Linux CUDA archive and validates extraction without launching GPU code. The training smoke test requires a patched worker and access to the cached SD 1.5 training components. It stages three synthetic images, checks two distinct conditioning prompts and runs three optimizer steps at 128 px and rank 4.

```sh
cargo test --locked --lib training::engine::tests::actual_installer -- --ignored
BOP_TEST_PLAKAT="$PWD/dist/bop-trainer-v2" cargo test --locked --lib training::tests::smoke_sd15_training -- --ignored --nocapture
BOP_TEST_PLAKAT="$PWD/dist/bop-trainer-v2" cargo test --locked --lib training::tests::native_bucket_mask_cache_resume -- --ignored --nocapture
```

The second training test uses v2 with masks, mixed aspect ratios and a 192 pixel budget. It checks encoding reuse and compares every output tensor after resuming from step two. See [verification results](VERIFICATION.md).

## Earlier v1 preview evidence and scope

The development worker used Rust 1.95.0 with the exact Plakat Cargo.lock, default features disabled, optimization level 1 for Candle core and level 3 for gemm-f32 and gemm-common. Linux x64 ran on Debian 13, AMD EPYC 9V74, a four core CPU quota and a 16 GiB memory limit. The x64 Windows GNU cross build used llvm-mingw. Windows execution, GPU training, SDXL and SD 2.1 runs remain unverified. These checks exercise file interoperability and the native workflow. They do not establish visual quality or a speed advantage over another trainer.

**Training fixture.** The Linux smoke test used the SD 1.5 FP16 Diffusers components at [451f4fe](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) and [CLIP tokenizer 32bd642](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41). The direct Hugging Face client request failed in the development environment. Files were cached separately and checked against upstream content hashes. First use downloading through the packaged worker remains unverified.

The dataset comprised three 160 × 128 synthetic square patterns in JPG, PNG and WebP, center cropped to 128 × 128. One sidecar provided “storm in winter” and two images used the trigger “white geometric square” alone. The job used one repeat, batch size 1, rank 4, learning rate 0.00015, and three CPU threads for Candle. The comparison run overlapped other development work. The worker samples random noise and timesteps.

**Earlier CPU build.** The opt-in test took 324.83 seconds including staging, loading cached weights and verification. The optimizer reported 4 minutes 46 seconds across three steps, averaging 95.4 seconds per step. Linux reported a peak trainer resident set of 9,590,316 KiB (9.15 GiB observed via `VmHWM`). The 8 GiB planning estimate for this configuration was low. Leave extra memory available for the trainer, desktop and application. A smaller test image reduces activation costs but the full SD 1.5 base still needs memory. This development CPU path is slow.

The worker encoded two distinct prompts and trained 128 rank 4 attention adapters. Both numbered checkpoints and the final export passed the structural and numeric checks and were indexed as SD 1.5 LoRAs. The final output was 1,649,848 bytes. The trial used cached weights and did not measure first use downloads. Ten offline training tests and the optional Linux CUDA installer extraction test also passed. The CUDA executable was not run.

**Apply a freshly trained adapter.** Set `BOP_TEST_EXPORT` to an unused absolute path ending in `.safetensors` when running the smoke test to keep the adapter. Set `BOP_LORA` to that path, and set `BOP_SD_CLI` and `BOP_SD15` as described in [generation checks](GENERATION.md). Run `cargo test --locked --lib generation::tests::apply_lora_and_edit -- --ignored --nocapture`.

The comparison used stable-diffusion.cpp 400a530, the SD 1.5 EMA-only FP16 checkpoint, two CPU threads, 128 × 128, two Euler A steps, CFG 4 and seed 42. The prompt was “sunrise above the mountains”. The first numbered checkpoint at weight 1 changed the baseline image. The renderer applied all 384 LoRA tensors. A second image pass with a half-width mask changed pixels in the selected region and preserved every protected pixel. Those three renders took 38.52 seconds together during training. A separate run repeated the comparison and masked edit with the final exported LoRA in 43.80 seconds. All 384 tensors applied again, the same-seed baseline changed, and the protected half remained unchanged.

**Optimized development run.** The locally compiled Plakat 7.21.0 CPU worker, built with release optimizations, default features disabled and the same patch, completed this fixture in 69.77 seconds. The optimizer reported 48 seconds and 16.3 seconds per step. Peak observed trainer RSS was 9,563,644 KiB, about 9.12 GiB. Relative to the earlier worker the wall time fell by 79 percent. Both jobs ran on a shared CPU with variable load. This is a pipeline check on a tiny dataset and has no quality score. The final LoRA passed the masked image test with 384 of 384 tensors applied. The optimized worker is local. The automatic installer still selects the previous verified CPU build.

### Corresponding source for v1

The [corresponding trainer source](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/v0.1.1/trainer-source.tar.gz) contains the complete modified `plakat-7.21.0/` tree, the original Plakat crate, the pinned Rust toolchain, build script, patch, notices and 432 dependency source crates used by the CPU builds. The original crate SHA-256 is `549e2c9a7491ccefe92854c0fa1c1e8520e151f32f115fddaa82eb3122b035a9`. The dependency set is the union of Cargo's locked Linux and Windows x64 GNU metadata with default features disabled. Each crate was checked against its Cargo.lock checksum. The .crate files are compressed tar archives. No training data, credentials or model weights are included.

The build script reads the supplied original crate from `target/`, checks the digest, and applies the patch in a fresh directory. `BOP_PREPARE_ONLY=1` stops after patching. The prepared source matched the tested Rust source tree. Use the development profile to reproduce the test configuration. A fresh build can contact the Cargo registry. Packaging stripped symbols after compilation. Redistribute the matching source archive and notices when offering the compiled worker.
