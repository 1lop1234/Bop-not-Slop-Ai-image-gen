# Native training worker v2

The v2 worker uses the pinned Plakat 7.21.0 and Candle 0.10.2 sources. BNO 0.2.0 installs this worker on Windows x64 and Linux glibc x64. It also recognizes the managed v1 path on upgrade. Selecting an existing v1 worker keeps the earlier behavior. Every v2 binary has a different name so the earlier worker stays available. For a custom executable use **Setup → Training → Locate Plakat**.

## What changes

- The attention layers now select differentiable operations when any input tracks gradients. Candle 0.10.2 implements the fused [softmax, layer normalization and SDPA](https://docs.rs/crate/candle-nn/0.10.2/source/src/ops.rs) operations used by Plakat with forward-only calls. In a previous SD 1.5 test every query and key up projection remained zero. Training now requires gradients for every adapter. Inference retains its fast path.
- With **Keep aspect ratios**, each staged image keeps its prepared width and height. Both dimensions must be multiples of 64 between 128 and 1024. Their product cannot exceed the area of the selected square resolution. SDXL also receives dimensions for the current sample. The worker still trains on one image per step.
- With **Focus on subject**, the worker reads an optional PNG beside each staged image using the extension `.mask`. It downsamples grayscale weights to latent resolution, normalizes them to mean one and weights the per-pixel squared error before averaging. Black excludes loss, white gives full emphasis and gray provides a transition. Missing masks use the entire image. Empty or mismatched masks fail the job.
- Optional FP32 CUDA training uses single precision for the encoders and training network. It can need substantially more VRAM than BF16. A compatible toolkit, driver and GPU build are still required. Hardware support and performance on GTX 10 series cards remain unverified. Use CPU if the GPU path cannot run.

## Caching and recovery

With **Reuse image and text encodings** enabled, the worker looks under `runs/.encodings-v2`. An entry binds the model family, device type and ordinal, precision, and the SHA-256 of the actual VAE or text encoder and tokenizer files. An image entry also binds the staged image bytes and dimensions. A prompt entry binds the effective prompt. Editing one caption can reuse the corresponding image latent. Cache hits avoid encoding even though startup still resolves, loads and fingerprints components. A latent stores one sample from the VAE distribution. Reuse holds that sample fixed across runs.

Cache files are local training data. They contain tensors derived from your images and text and can consume disk space. After closing BNO, clear the directory to reclaim space. Incomplete or corrupt entries regenerate on demand. Clearing the cache can change the trajectory of a resumed run because the VAE draws a new latent.

Each numbered LoRA checkpoint has a separate `.bnostate` file containing FP32 adapter weights, both AdamW moments, optimizer step, warmup state and the seed for per-step noise and timesteps. The checksum binds this data to the exact saved LoRA, step, model components, dataset order, captions, masks, rank, resolution, precision, learning rate and device. A changed or corrupt pair is rejected. A standalone checkpoint without its companion restores the public adapter weights and starts AdamW with a 50-step warmup. A crash between the two atomic writes can leave a weights-only checkpoint. The final export remains a standard LoRA. Each optimizer file can take about six times the space of its FP16 LoRA. Keep it with the numbered checkpoint for recovery.

## Maintainer verification

Use the project's Rust toolchain and the SDK for the target. The build script accepts CPU, CUDA, cuDNN and Metal targets. The SDK and Rust target must correspond. To stage the code and run the focused offline-capable tests with dependencies available locally, use the following commands from the project root.

```sh
source_dir=$(BOP_PREPARE_ONLY=1 bash scripts/build-trainer.sh cpu)
RUST_FONTCONFIG_DLOPEN=1 cargo test --locked --config "$source_dir/.cargo/bno.toml" --manifest-path "$source_dir/Cargo.toml" --no-default-features --lib -- sd_train::studio::tests
```

The CPU build applies [a narrow Candle patch](../scripts/candle-core-0.10.2.patch) to a separate, checksum-verified copy under the build directory. The patch skips unnecessary gradients for frozen convolutions and matrix operands while preserving gradients to trainable tensors. Cargo's registry and the original lockfile stay unchanged. Set `BNO_SELECTIVE_GRADS=0` to keep the original Candle behavior. Accelerator builds default to the original implementation until each backend is verified. To test selective gradients on one, set `BNO_SELECTIVE_GRADS=1`. Use the `--config` argument above only when selective gradients are enabled.

The worker uses `--bop-studio` to enable v2 features. The app sets `BNO_TRAIN_CACHE` to an absolute cache directory, `BNO_MASKS=1` for masks, `BNO_BUCKETS=1` for native staged dimensions and `BNO_FP32=1` for the explicit CUDA precision override. The plain CPU build is `bop-trainer-v2`. The backends add `-cuda`, `-cuda-cudnn` or `-metal` before any operating system extension.

## Evidence and limits

Rust 1.95.0 built the worker for `x86_64-unknown-linux-gnu` with the upstream lockfile, default features disabled, LTO off, 16 code generation units and stripped symbols. The local validation builds used the release dependency profile with `profile.release.package.plakat.opt-level=0` and `profile.release.package.plakat.codegen-units=64` to reduce compile time. The selective build also used `profile.release.package.candle-transformers.opt-level=0`. The computational kernels in Candle core and GEMM retained release optimization. No GPU was available.

Five isolated Rust tests passed with both stock and patched Candle. They cover AdamW parity with Candle's implementation, checkpoint continuation and corruption, normalized mask loss and gradients, cache invalidation, dimensions, and gradients with either matrix or convolution operand frozen. In two local passes of a 15-iteration, single-thread CPU backward benchmark with a 128-channel convolution and a matrix multiply, median times were 29.4 and 30.5 ms with stock Candle, and 27.2 and 25.8 ms with the selective patch. The tests ran on a shared machine. This is a small operation benchmark, and the timing does not predict whole-job speed.

On Linux x64, an SD 1.5 CPU run used three synthetic images, 128 × 192, 192 × 128 and 128 × 128, with grayscale masks, rank 4 and two distinct prompts. Resuming from step one of two reused all three latents and both conditions. Both the original and selective backward passes matched the uninterrupted run bit for bit across all 384 exported tensors. The selective resume used 5,089,700 KiB (4.85 GiB) of peak resident CPU memory observed via Linux VmHWM. The original backward pass exceeded 10 GiB resident memory during a separate resume. Shared machine load and the differing validation build settings limit the comparison. All 128 up projections had nonzero values, including all 64 query and key matrices. This checks computation and checkpoint recovery. It does not establish visual quality, full training speed, cross-device reproducibility, GPU compatibility, or native SDXL and SD 2.1 execution.

Before distributing a v2 worker, preserve [the upstream and dependency notices](trainer-licenses/README.md), both patches, the [v2 Rust module](../scripts/worker/studio.rs), the exact build inputs and their corresponding sources. See the [0.2.0 worker source and dependencies](https://raw.githubusercontent.com/1lop1234/Bop-not-Slop-Ai-image-gen/downloads/v0.2.0/trainer-source.tar.gz).
