# Local rendering and refinement

The Rust desktop app prepares an isolated job directory, constructs an argument list, monitors sampling and verifies the resulting PNG. The optional native renderer is [stable-diffusion.cpp at 400a530](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1352-400a530), an MIT licensed C++ renderer built on GGML. The app uses the local CLI, without a server or Python. Model inference takes place in that process. A new process for each job puts a fixed cost on repeated generations and frees its device memory on exit.

## First image

1. Open Setup and choose a renderer compatible with your OS and graphics driver. Choose CPU for compatibility testing on x64. On a multi-GPU system, leave the backend set to auto unless you know the corresponding device names.
2. Choose your own compatible checkpoint or review the [SDXS model card](https://huggingface.co/concedo/sdxs-512-tinySDdistilled-GGUF) and terms before downloading the optional 683 MB draft model. The card declares OpenRAIL++. Use SDXS with one step, CFG 1, automatic sampling and a 512 × 512 canvas. Its tiny architecture favors drafts. Use a matching standard SD checkpoint for typical artist LoRAs and image editing.
3. In Create, enter a prompt and generate. A completed PNG has no embedded prompt or private filesystem paths. Keep your project history for the settings.
4. To adapt an image, select a source image and a mask matching either the source dimensions or the output canvas. White requests changes and black protects the original. Gray feathers the transition. For matching canvas dimensions, the adapter restores protected pixels after decoding so even VAE reconstruction cannot alter those areas. Changing the canvas size resizes the source.
5. Optionally select a [preconverted ADetailer YOLOv8 detection model](https://huggingface.co/exe-ai-harness/adetailer-yolov8-safetensors), available for faces or hands. These optional files are labeled AGPL-3.0. The app runs a fixed local detector program on CPU and imports up to 32 editable boxes. No matches is a valid result. This implementation uses boxes, without segmentation or automatic cropping. Only use weights whose terms you accept.

### Compatibility

| System | Setup downloads | Observations |
| --- | --- | --- |
| Linux x64 | CPU, Vulkan, CUDA 12 | CPU release launched on Debian 13. The official builds target Ubuntu 24.04. GPU testing remains open. |
| Windows x64 | CPU, Vulkan, CUDA 12 with runtime | CPU and Vulkan archive contents and checksums inspected. Windows execution remains open. |
| macOS arm64 | Metal | Upstream artifact exists. OS compatibility and execution remain open. |

Vulkan requires a compatible graphics driver. Choosing an explicit backend requires a renderer built for it. On unsupported platforms, the menu omits downloads. A manually supplied local executable must be trusted and implement the pinned CLI. The app does not verify manually supplied executables.

Use SafeTensors or GGUF files. Do not rename arbitrary files to these extensions. The standard SD workflow expects a [full checkpoint](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/sd.md). Some newer architectures use a separate diffusion model with matching VAE and text encoder files. The slots available to the adapter are CLIP-L, CLIP-G, T5-XXL and LLM. Use a complete file for checkpoints instead of a directory of raw Diffusers files. In particular, the tested SD 1.5 standalone Diffusers UNet was rejected by this renderer. Verify each model combination before relying on it.

### Performance choices

* **Memory mapping** lets the OS page weights on demand. Keep models on a local SSD when possible. The engine chooses attention implementations, automatically fits weights to available memory and batches classifier-free guidance where supported. [Device and memory controls](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/guides/backend.md)
* **Low memory mode** tiles the VAE and runs both guidance branches separately. This trades time for a smaller working set and tiling may change seams or fine detail. The optional VRAM budget is in GiB. Leave some memory for the desktop. Other allocations can push process memory above this budget.
* **Step caching** defaults to off. For a quick experiment try UCache on a UNet such as SDXL or EasyCache on DiT. Spectrum targets both. These [approximate methods](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/guides/caching.md) can change image quality. Compare identical prompts and seeds, and disable cache for a reference render.
* **Adapters** receive private, collision-free aliases. A hard link avoids duplicate storage on the same filesystem. Other volumes may need space for temporary copies. The engine selects [LoRA application mode](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/lora.md) according to weight format and placement. Set a weight to zero to skip it.
* **Downloads** use HTTPS with a fixed release, file size and SHA-256 digest. The installer omits the server and launch scripts, retains bundled notices and resolves local shared library aliases without creating symlinks. Earlier installations stay available. Canceled engine and starter downloads restart from the beginning. Existing starter files are checked by hash and cannot be overwritten accidentally.
* **Privacy** keeps prompts in the temporary job directory instead of command lines. The adapter rejects inline file tags and never runs scripts from a model package. Temporary files are removed on normal return or cancellation. A hard process crash can leave a job directory on disk.

### Engineering references

[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/f8fb54273a50e328c92b93cf3e62aa5c7e2b9f71) documents attention, memory management and offloading tradeoffs. [Candle](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-examples/examples/stable-diffusion) and [Plakat](https://github.com/vulogov/plakat/tree/3a39788269d723b91ae97fa5f17c5f3f9ae45cdd) offer Rust pipelines. [Burn](https://github.com/tracel-ai/burn/tree/689de0e61ba842cf88fcc1ecb2793ef757e0104a) offers accelerated tensor backends and model import. The initial renderer choice combines packaged Vulkan and CPU binaries with GGUF loading, LoRAs and [YOLOv8 detector support](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/adetailer.md). This comparison covered documented features. It did not benchmark competing renderers.

### Reproduction

Run `cargo test --locked --lib generation` for deterministic offline tests. To run the integration suite, set the environment variables below to absolute paths and use `cargo test --locked --lib generation -- --include-ignored --nocapture`. This explicitly downloads the CPU renderer on x64, or Metal on Apple Silicon, and both community detector files. Review upstream terms first. Test files are never included in the project.

| Variable | Fixture |
| --- | --- |
| BOP_SD_CLI | Native CLI from the pinned release |
| BOP_SDXS | SDXS Q8_0 GGUF from the linked model card |
| BOP_DETECTOR | face_yolov8n.safetensors from the linked conversion |
| BOP_PORTRAIT | A local image with a visible adult face |
| BOP_SD15 | [SD 1.5 EMA-only FP16](https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/blob/main/v1-5-pruned-emaonly-fp16.safetensors) |
| BOP_LORA | Compatible SD 1.5 adapter. The smoke test used [Detail Enhancer version 87153](https://civitai.com/api/v1/model-versions/87153). |

Three sequential Linux CPU runs of the pinned CLI on an AMD EPYC 9V74 host with a four-core cgroup quota used two worker threads, SDXS Q8_0, 256 × 256, one step, CFG 1, seed 42, memory mapping and the prompt “misty mountains at sunrise”. Fresh processes took 5.57, 8.32 and 6.86 seconds under concurrent development load. All three PNGs had the same SHA-256 digest. The maximum observed renderer RSS was 689,816 KiB. This is a small repeatability and resource check. It provides no evidence of a speed or accuracy gain against Forge or a GPU.

The local SD 1.5 smoke test used a 128 × 128 canvas and two steps to exercise the integration, with no subjective quality assessment. The Civitai adapter changed the output at a fixed seed. The engine reported applying 216 adapter tensors in the text encoder and 576 in the diffusion model. A masked image pass changed pixels on the selected side and preserved every pixel on the protected side. YOLOv8n found a face in a generated adult portrait and returned no boxes for the landscape test. Both detector downloads passed verification. The hand detector ran on the same landscape and returned no boxes. Positive hand detection, detector accuracy, SDXL generation and accelerated GPU paths remain unmeasured.

With Rust 1.95.0 on Linux x64, the scoped generation test suite passed all 15 tests including five opt-in integration tests. The offline subset passed all 10 tests. The setup artifacts, test models and sample images are external to this repository.
