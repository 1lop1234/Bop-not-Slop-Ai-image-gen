# Hardware recommendations

## Test image speed in 0.3.0

After you close Welcome, a small invitation appears once in the bottom right of Create when BNO is idle, the engine and selected model files are present and at least two CPU threads are available. It stays for 15 seconds and gives you more time on hover. Dismiss it or open **Setup → Hardware → Test image speed** later.

Open the preview and choose **Run test** to compare two CPU thread settings with the same engine, model and memory settings. BNO makes six temporary 256 × 256 drafts with a fixed prompt, seed and one generation step. Each setting gets one warmup and two timed drafts. You can cancel the test.

BNO suggests a change only if both timed drafts finish faster and their average time drops by at least 10%. Choose the suggested setting to use it in Create. The test does not measure image quality, full resolution performance or training speed.

## Hardware detection

Open **Setup → Hardware** to inspect the launch snapshot. BNO checks this in the background and keeps manual engine selections. Memory can change as other programs start. Several GPUs do not share one memory budget. On machines with multiple NVIDIA devices, BNO omits the single GPU memory warning because the driver's device order may differ from the trainer's.

- On Windows and Linux x64, first setup tests a Vulkan renderer when a loader or render device is present and falls back to CPU when that check fails. A loader alone does not establish GPU compatibility. Supported NVIDIA computers can also install the optional CUDA renderer.
- On Windows, display adapters and physical memory come from Win32. Linux reads DRM and memory information, accounting for cgroup v2 limits when available. An optional NVIDIA driver query adds compute capability, driver version and VRAM. Missing or incompatible tools leave these fields unknown.
- On Apple Silicon, the matching renderer and trainer use Metal. The upstream trainer only supports a shared trigger.
- The managed Windows and Linux x64 trainer uses FP32 on CPU. The standard CUDA trainer uses BF16 on GPU. A GTX 1070 (compute capability 6.1) can be useful for rendering with compatible drivers but lacks native BF16. Keep the CPU trainer on this hardware. NVIDIA compute capability 8.0 or newer is a candidate for the CUDA trainer. The exact GPU build, driver, libraries and available memory still need testing. Intel and AMD Vulkan rendering does not enable CUDA training.

## VRAM controls

**Create → Performance → VRAM** starts on Auto. Let the renderer choose its budget first. If an image runs out of memory, enable **Save memory** to tile VAE work and split guidance into two passes. **Limit VRAM** sets a budget for the renderer's managed GPU buffers. The driver, other applications and other allocations can push total usage higher. The initial suggestion reserves 768 MiB of detected headroom, rounds down to whole GiB and uses 4 GiB if no estimate is available. These options can slow generation, change fine detail and disable warm renderer reuse.

**Train → VRAM & RAM** shows an estimate for the current selection. **Smaller crops** caps training resolution at 256 pixels for SD 1.5 or SD 2.1 and 384 pixels for SDXL. It keeps your original files and restores the previous resolution when disabled. The lower resolution can lose detail. The option also affects the exported Kohya resolution. **Force CPU** is available for compatible patched GPU workers. The standard managed trainer on Windows and Linux x64 already uses system RAM. Training has no hard VRAM budget.

**Train → Image preparation → FP32 GPU · experimental** is available with a [v2 CUDA build](ENGINE.md). Single precision avoids the BF16 requirement and can use substantially more VRAM. The compiler toolkit and runtime must still support the specific GPU. GTX 1070 compatibility and speed remain untested.

## Optional training builds

The [trainer build script](../scripts/build-trainer.sh) uses the pinned Plakat 7.21.0 source and applies the per-image caption patch to every backend. The v2 names keep existing builds available. GPU builds add a backend suffix.

| Build argument | Output under dist | Requirements |
| --- | --- | --- |
| cpu | bop-trainer-v2 | Standard Rust toolchain and C/C++ build tools |
| cuda | bop-trainer-v2-cuda | CUDA toolkit including nvcc on PATH |
| cudnn | bop-trainer-v2-cuda-cudnn | CUDA toolkit plus matching cuDNN headers and libraries |
| metal | bop-trainer-v2-metal | macOS with Xcode Metal tools |

Windows filenames end in .exe. See the [training guide](TRAINING.md) for target and build examples. CUDA and cuDNN require compatible runtime libraries on the computer running the trainer. Use **Setup → Training → Locate Plakat** to select a trusted build. Keep a CPU copy available. If the selected GPU build cannot load or run, select the CPU trainer before retrying. CUDA and cuDNN builds have not been validated on Windows here.

To compare backends, use the same dataset, goal, captions, base, crop, rank and learning rate. Measure preprocessing separately from seconds per step. Verify a completed adapter in Create using identical prompts and seeds. Record the actual device used. The patched worker can fall back to CPU when device initialization fails, so a GPU filename alone does not establish GPU execution.
