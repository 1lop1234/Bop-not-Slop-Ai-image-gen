# Train a style LoRA

Open **Train** and choose an ordinary folder containing at least three PNG, JPEG or WebP files. Keep the images directly inside the folder. A name like `Cloud studies` works. The original directory stays untouched. The app reads image dimensions and matching UTF-8 `.txt` files, skips subfolders and links, and warns about unreadable images, crops or missing captions.

1. Select **SD 1.5**, **SD 2.1** or **SDXL**. Training uses the worker's standard base for that family. Choosing a specific local checkpoint in Create does not change the training base. See the source and licensing information below before starting.
2. Enter a short trigger such as `in cloudglass style`. With **Use .txt captions with trigger** enabled on the managed Bop trainer, `sky.jpg` can use `sky.txt`. The trigger comes first and is added only if the caption does not already begin with it. Missing or unusable captions fall back to the trigger. Without that option the entire set shares the trigger.
3. Check the crop and step count. Preparation applies image orientation, center crops to a square, composites transparency on white and resizes with Lanczos. Wide subjects may lose important details at the edges. For better control, import your own square crops. The worker sees one staged copy per image. The app removes these temporary files after completion or cancellation. A hard crash can leave temporary files under the local run directory.
4. Choose repeats. For example, nine images and ten repeats give 90 optimizer steps. A higher count can overfit. A larger rank adds capacity and costs memory. The displayed memory budget is a rough estimate and does not measure device allocations. Start small if memory is tight.
5. Start training. Preliminary steps load the base, encode prompts and images, then prepare the trainable UNet. The progress counter tracks completed optimizer steps. At completion the app checks the Kohya adapter structure, tensor sizes, rank, alpha, finite values and nonzero updates before adding it to the library. Use it with the matching generation family and trigger.
6. Compare intermediate `style-sd15-stepN.safetensors` or equivalent files in the run directory. Try a fixed prompt, seed, size and sampler at each checkpoint. The last step can be worse than an earlier one. To resume, choose a numbered checkpoint with the same base and rank. Preserve the data, order and conditioning. Set total steps higher than the checkpoint's step. Plakat restores adapter weights and the step number, then restarts AdamW with a warmup. The result can diverge from an uninterrupted run.

**Starting point for SDXL**. The [upstream watercolour experiment](https://github.com/vulogov/plakat/blob/a7c8622dda893a3ce406f8ea1f951c658cc7fb13/corpus/style_train.sh) used 512 px, rank 16, a learning rate of 0.00015 and 90 steps. Adjust to your dataset. The 128 px setting is useful for pipeline tests and loses fine detail. CPU jobs can take a long time. The app never moves a dataset to a hosted trainer.

## Preparing SD 1.5

For SD 1.5, the optional **Prepare training files** action in Setup downloads the pinned tokenizer, VAE, text encoder and UNet used in the Linux test. Review the linked terms first. The app checks the size and SHA-256 of all four files and stores them under `training-base` in its own data directory. Its queue supports cancellation and retry using HTTP ranges for these components. A failed hash check keeps the partial file out of service. Rerunning setup verifies completed components again. If you already have these weights in a shared Hugging Face cache, you can skip this action to avoid another copy.

Once complete, the app directs SD 1.5 training jobs to this cache through `PLAKAT_CACHE_DIR`. The user's global Hugging Face settings and files remain untouched. SDXL and SD 2.1 continue to use the trainer's normal Hub client.

## Weight sources and privacy

| Family | Upstream weights |
| --- | --- |
| SD 1.5 | [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| SD 2.1 | [SD 2.1 mirror](https://huggingface.co/nlightcho/stable-diffusion-2-1) |
| SDXL | [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [FP16 VAE fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) on GPU |

Without a prepared cache, the local worker uses [Plakat's Hugging Face aliases](https://github.com/vulogov/plakat/blob/a7c8622dda893a3ce406f8ea1f951c658cc7fb13/src/hf/mod.rs), including a fallback [CLIP tokenizer](https://huggingface.co/openai/clip-vit-large-patch14). It retrieves uncached components on first use. Reserve several GB of disk space for the selected base and extra space for the image cache and checkpoints. Upstream resolves current Hugging Face revisions. Model weights are separate from the pinned worker source and release checksums. Do not share private logs. The trainer receives the trigger and paths as local process arguments.

**Export dataset.toml** creates a dataset config for [Kohya sd-scripts](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/docs/config_README-en.md). It records the original folder path, `num_repeats`, `caption_extension`, resolution and a trigger as `class_tokens`. That tool uses the trigger only if the caption file is absent and may use different image preprocessing. Exporting the config does not invoke Python.

## Native engine and build

The separate Rust worker is based on [Plakat 7.21.0](https://github.com/vulogov/plakat/releases/tag/v7.21.0) and Candle 0.10.2. The studio downloads the matching verified trainer on first use. Use Setup to choose a different trusted build.

| Worker | What to expect |
| --- | --- |
| Managed x64 CPU | Uses FP32 for training. The original Plakat 7.21.0 CPU build failed with unsupported BF16 matrix multiplication on Linux. |
| Optional Linux x64 CUDA download | Requires NVIDIA hardware with BF16 support and compatible CUDA 12.4 libraries. Only shared trigger conditioning is available in the upstream build. |
| Optional Apple Silicon Metal download | Requires a compatible Metal environment. Only shared trigger conditioning is available in the upstream build. |
| Patched CUDA or Metal build | Build the worker with the corresponding feature for per-image captions. Neither GPU path has been validated on hardware here. |

The installer verifies exact release size and SHA-256 and extracts only the executable. Original upstream CPU downloads are unavailable in the UI because of the BF16 failure. The [patch](../scripts/plakat-7.21.0.patch) selects FP32 on CPU, leaves GPU training in BF16, skips constructing an unused inference UNet during dataset encoding and caches each distinct prompt embedding once per run. Repeats reuse VAE latents. An interrupted run needs to encode its dataset again.

For maintainers, [build-trainer.sh](../scripts/build-trainer.sh) checks the exact source archive, applies the patch, and builds with the upstream Cargo lockfile and optional features disabled by default. It requires Bash, Git, curl, tar, a C/C++ compiler and Rust 1.95.0. The target defaults to the Rust host. For Windows, use a developer environment with the appropriate SDK. CUDA also requires its toolkit and libraries. The script writes the worker to `dist/`. Keep the [worker notices and corresponding source](trainer-licenses/README.md) alongside distributions.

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
BOP_TEST_PLAKAT="$PWD/dist/bop-trainer" cargo test --locked --lib training::tests::smoke_sd15_training -- --ignored --nocapture
```

## Preview evidence and scope

The development worker used Rust 1.95.0 with the exact Plakat Cargo.lock, default features disabled, optimization level 1 for Candle core and level 3 for gemm-f32 and gemm-common. Linux x64 ran on Debian 13, AMD EPYC 9V74, a four core CPU quota and a 16 GiB memory limit. The x64 Windows GNU cross build used llvm-mingw. Windows execution, GPU training, SDXL and SD 2.1 runs remain unverified. These checks exercise file interoperability and the native workflow. They do not establish visual quality or a speed advantage over another trainer.

**Training fixture.** The Linux smoke test used the SD 1.5 FP16 Diffusers components at [451f4fe](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) and [CLIP tokenizer 32bd642](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41). The direct Hugging Face client request failed in the development environment. Files were cached separately and checked against upstream content hashes. First use downloading through the packaged worker remains unverified.

The dataset comprised three 160 × 128 synthetic square patterns in JPG, PNG and WebP, center cropped to 128 × 128. One sidecar provided “storm in winter” and two images used the trigger “white geometric square” alone. The job used one repeat, batch size 1, rank 4, learning rate 0.00015, and three CPU threads for Candle. The comparison run overlapped other development work. The worker samples random noise and timesteps.

**Measured run.** The opt-in test took 324.83 seconds including staging, loading cached weights and verification. The optimizer reported 4 minutes 46 seconds across three steps, averaging 95.4 seconds per step. Linux reported a peak trainer resident set of 9,590,316 KiB (9.15 GiB observed via `VmHWM`). The 8 GiB planning estimate for this configuration was low. Leave extra memory available for the trainer, desktop and application. A smaller test image reduces activation costs but the full SD 1.5 base still needs memory. This development CPU path is slow.

The worker encoded two distinct prompts and trained 128 rank 4 attention adapters. Both numbered checkpoints and the final export passed the structural and numeric checks and were indexed as SD 1.5 LoRAs. The final output was 1,649,848 bytes. The trial used cached weights and did not measure first use downloads. Ten offline training tests and the optional Linux CUDA installer extraction test also passed. The CUDA executable was not run.

**Apply a freshly trained adapter.** Set `BOP_TEST_EXPORT` to an unused absolute path ending in `.safetensors` when running the smoke test to keep the adapter. Set `BOP_LORA` to that path, and set `BOP_SD_CLI` and `BOP_SD15` as described in [generation checks](GENERATION.md). Run `cargo test --locked --lib generation::tests::apply_lora_and_edit -- --ignored --nocapture`.

The comparison used stable-diffusion.cpp 400a530, the SD 1.5 EMA-only FP16 checkpoint, two CPU threads, 128 × 128, two Euler A steps, CFG 4 and seed 42. The prompt was “sunrise above the mountains”. The first numbered checkpoint at weight 1 changed the baseline image. The renderer applied all 384 LoRA tensors. A second image pass with a half-width mask changed pixels in the selected region and preserved every protected pixel. Those three renders took 38.52 seconds together during training. A separate run repeated the comparison and masked edit with the final exported LoRA in 43.80 seconds. All 384 tensors applied again, the same-seed baseline changed, and the protected half remained unchanged.

**Profiling lead.** [Candle 0.10.2 backpropagation](https://docs.rs/crate/candle-core/0.10.2/source/src/backprop.rs) computes gradients for both operands in the convolution and matrix multiplication branches. The style optimizer only updates adapter variables. Profile the cost of computing and holding gradients for frozen base weights before considering a narrower backward pass. Any proposed change should compare adapter gradients and losses on fixed inputs and measure memory and timing on each backend. The supplied worker retains Candle's backward pass unchanged.

### Corresponding source

The [corresponding trainer source](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/v0.1.1/trainer-source.tar.gz) contains the complete modified `plakat-7.21.0/` tree, the original Plakat crate, the pinned Rust toolchain, build script, patch, notices and 432 dependency source crates used by the CPU builds. The original crate SHA-256 is `549e2c9a7491ccefe92854c0fa1c1e8520e151f32f115fddaa82eb3122b035a9`. The dependency set is the union of Cargo's locked Linux and Windows x64 GNU metadata with default features disabled. Each crate was checked against its Cargo.lock checksum. The .crate files are compressed tar archives. No training data, credentials or model weights are included.

The build script reads the supplied original crate from `target/`, checks the digest, and applies the patch in a fresh directory. `BOP_PREPARE_ONLY=1` stops after patching. The prepared source matched the tested Rust source tree. Use the development profile to reproduce the test configuration. A fresh build can contact the Cargo registry. Packaging stripped symbols after compilation. Redistribute the matching source archive and notices when offering the compiled worker.
