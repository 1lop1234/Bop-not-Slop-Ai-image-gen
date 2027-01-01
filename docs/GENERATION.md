# Local rendering and refinement

The Rust desktop app prepares an isolated job directory, constructs an argument list, monitors sampling and verifies the resulting PNG. The optional native renderer is [stable-diffusion.cpp at 400a530](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1352-400a530), an MIT licensed C++ renderer built on GGML. Inference runs locally in a separate process. It requires no Python environment or server.

## Sampling in Create

**Steps** controls how many sampling steps each image gets. Drag the slider or click the number to enter 1 to 250. Fewer steps generally shorten sampling. To compare, keep the model, prompt, dimensions and seed fixed. Start with the settings recommended by the model author. Model loading, decoding and extra passes also take time.

**Batch count** queues 1 to 100 images, one at a time. Each starts with the same settings and a different seed, beginning at the displayed seed and adding one per image. The count returns to one on restart. **Interrupt batch** stops the running image and cancels the remaining images in that batch. Completed images stay in History. If one render fails, BNO stops the rest of its batch. Retry an individual image in Queue.

**Step previews** shows a small, approximate image during generation. The [pinned engine](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/include/stable-diffusion.h#L305-L363) projects the current denoised image at each step. Drafts can look very different from the final decode. Only the finished image goes to History. Disable the option before starting a job to avoid preview overhead or to use a custom engine without preview support. **Interrupt** stops a single render.

## Live Canvas and repeat renders

Enable **Live Canvas** in Create to try prompt changes. After a 450 ms pause, BNO starts a temporary draft and discards outdated results. Drafts stay out of History. **Generate final** uses the full settings and stops previewing. Standard previews use up to eight steps at up to 448 pixels on the longer side. SDXS uses a single step at up to 512 pixels. Image edits, split models and unsupported combinations keep their normal manual controls.

For supported standard checkpoints, **Draft**, **Balanced** and **Studio** set 12, 24 and 32 steps. Presets keep the selected model and adapters. More steps take longer and do not guarantee a better result.

Compatible managed CPU and Vulkan installs on Windows and Linux x64 can keep a model loaded between text prompts. The worker expires after 90 seconds idle. Changing a model, adapter or backend can force a reload. Custom engines, CUDA, low memory mode and image edits use the CLI path. Set <code>BNO_DISABLE_WARM_RENDER=1</code> before starting BNO to compare with the CLI.

### Accelerated previews

On a standard SD 1.5 or SDXL checkpoint, **Live Canvas** offers a family specific [LCM adapter](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/lcm.md). Review the [SD 1.5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/tree/cf2fced511dbe7e26c8d1d397e728fbab875db4b) or [SDXL](https://huggingface.co/latent-consistency/lcm-lora-sdxl/tree/a18548dd4956b174ec5b0d78d340c8dae0a129cd) terms before downloading. The files are 135 MB and 394 MB respectively. After installation, turn Live Canvas back on and select **LCM · 4 steps**. The preview uses the selected model and LoRAs, adds the acceleration adapter at weight 1 and samples at guidance 1. This can change composition, negative prompt response and detail. The final render retains your original settings. The additional adapter requires an available LoRA slot.

## Character reference availability

The experimental panel is hidden in 0.3.0. No BNO checkpoint has been released for it. A future build must list the file size and SHA-256 of each approved checkpoint in the [model checks](../src/app/files.rs). The selected local base must pass that check. An SDXL label, a familiar filename or an installed adapter cannot unlock the feature.

Changing models clears the active reference. Old jobs keep their original records. A previous reference cannot silently run on an unsupported model. **Train → Character** is a separate LoRA training goal.

## Finishing controls

For standard SD checkpoints the [pinned renderer](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/src/model/integrations/sd.cpp) rounds image dimensions to 64 pixel increments. When you enter or import different dimensions, **Canvas → Fit** shows the nearest supported size. Select Fit to apply it. Compatible settings stay intact and custom engines retain manual control.

Open a section in the right panel of **Create**, then switch on the desired operation. Hover or focus controls for guidance. These controls default to off. The maximum final width and height are 4096 pixels. Budget extra time and memory for each pass.

* **ControlNet** accepts a compatible local SD 1.5 or SDXL SafeTensors network and a prepared control image. For example, supply an edge map for Canny or a pose map for OpenPose. The guide type selects the mode on SDXL Union networks. A specialized network uses its own mode. Match your network to the checkpoint and reselect it if you change families. ControlNet pauses Live Canvas and uses the CLI. For SD 1.5, **Get** offers the [converted Canny weights](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors/blob/ab830a51c5c573a5b85bfdbaa3ae0ab7e1baf5f7/control_v11p_sd15_canny_fp16.safetensors) after you choose Canny. Review [the original model terms](https://huggingface.co/lllyasviel/control_v11p_sd15_canny) and the conversion page. The original Diffusers tensor names are incompatible with this renderer.
* **High resolution** enlarges a standard SD latent image and samples again before decoding. Adjust the scale, second pass steps and denoising strength separately. The engine receives explicit dimensions rounded up to a multiple of 64.
* **Regional prompts** lets you draw up to four boxes and write a prompt for each. Clear a source mask first. Each box adds a masked pass after high resolution sampling and before automatic detail. Later boxes can repaint earlier ones where they overlap.
* **[ADetailer](#adetailer)** can automatically refine faces, hands, people and other detected areas. In Create, open the section below Step previews.
* **Upscale** enlarges the image after any detail pass. Lanczos uses local resampling. ESRGAN requires a SafeTensors upscaler matching the selected 2× or 4× factor. The optional [RealESRGAN x4plus](https://huggingface.co/Comfy-Org/Real-ESRGAN/tree/5fd49b7b278836f48af63ecd314d0f98ab336105) download is about 67 MB. Review its terms, download, then select **Use RealESRGAN**. The model runs in a separate local upscaling pass.
* **History → Compare with original** shows the image from before regional prompts, automatic detail or upscaling alongside the result. The original is saved next to the result as a separate PNG when one of these operations modifies the image. Opening a branch restores the local settings. Portable recipes exclude local asset paths.

## ADetailer

For a quick portrait, choose an SD 1.5 or SDXL checkpoint, open **Create → Sampling → ADetailer**, enable the first pass and choose **Face**. Download a detector from the panel if needed. Leave both prompts empty to use your main prompts and try one image. To refine an existing image without sampling the whole picture again, select it as the source and check **Skip img2img**. BNO fits it to the selected output size. No detections leave the input to that pass unchanged.

### Detectors and passes

Four tabs are shown initially. Use **+** for up to eight. Only enabled passes run. Each receives the previous result. For example, refine a person first, then use a second pass to improve faces. Every separate area adds rendering time. Limit the number of areas or merge them to reduce the number of edits.

| Detector | What it finds |
| --- | --- |
| [Face, Portrait and Hand](https://huggingface.co/exe-ai-harness/adetailer-yolov8-safetensors) | YOLOv8 SafeTensors boxes. Portrait uses a larger face model. Use 640 px for speed or 1024 px for smaller targets. |
| [Person](https://huggingface.co/mobilint/YOLOv8n-seg/tree/c0a57c1c4851048fe39a0b0d6523e58c3b435953) | COCO YOLOv8n segmentation at 640 px. Blank selects people. Enter class names or numbers separated by commas, such as `person, dog`, or `*` for all 80 classes. |

Choose **Add detector folder** to list compatible YOLOv8 SafeTensors files. Manage folders and rescan under **All passes**. BNO checks up to 12 folders, four levels deep, and lists up to 128 detectors.

The optional weights are labeled AGPL-3.0. Review their terms before downloading. Person uses the verified ONNX model and Microsoft ONNX Runtime 1.22.0 on Windows x64 or glibc Linux x64. Keep the runtime folder beside the model. On Windows the Microsoft Visual C++ x64 runtime may be required. BNO does not execute pickle files, Python extensions or model scripts.

Use `[PROMPT]` in either field to include the corresponding original text. Use `[SEP]` between different prompts for consecutive areas. BNO repeats the last entry for additional areas. Put `[SKIP]` alone in a positive entry to leave that area alone. For example, sort from left to right and use `[PROMPT], silver glasses [SEP] [SKIP]` to refine the leftmost face only. Continue to add LoRAs using the stack.

### Adjust a pass

- **Detection** filters by confidence and area as a fraction of the canvas. Top K keeps the largest or most confident matches. Zero keeps all detected targets, up to 32. Choose the order for assigning prompts.
- **Mask preprocessing** moves, grows, shrinks, merges or inverts regions. Positive X moves right and positive Y moves up. Invert after merging to edit the background. A manual mask also protects areas outside your selection. Blur softens the blend.
- **Inpaint parameters** set denoising and the context padding around a crop. Turn off **Inpaint only masked** for full canvas context. Set a separate resolution or choose Off for the original size, Strict for roughly one megapixel or Free to preserve the pixel budget at the detected aspect ratio. Automatic sizes use multiples of 64 between 128 and 2048 on each side. The output stays at the canvas size.
- Override steps, CFG, sampler, scheduler, initial noise, checkpoint, VAE or text encoders per pass. Keep the model family, LoRAs and control weights compatible. Dynamic denoising scales by the uncovered fraction raised to the selected power. Set it to zero for constant strength. **Restore faces** runs another gentle masked diffusion pass with a face detector.
- **ControlNet** can inherit the main control or use its own model, guide, weight and start and end fractions. The guide follows the selected crop. With no guide, Canny builds an edge map and Tile or Repaint uses the crop. Supply a prepared guide for other modes.
- Pass options let you reuse the seed for all areas, save the pre-detail image or save the combined mask for each pass in a selected directory. By default these optional files go beside the output. History keeps the original for comparison after edits.

BNO implements the image controls from [Forge Neo ADetailer](https://github.com/Haoming02/ADetailer-Neo) with the pinned native renderer. The detector catalog, sampling algorithms and face restoration differ from Forge. Python integrations, arbitrary `.pt` models, MediaPipe, YOLO-World, Forge extension scripts and third-party ControlNet preprocessors are unavailable. An existing 0.3.1 pass keeps its detector and prompts and starts in merged, full canvas mode.

## Export an image

Choose **Export** under the result in Create or **Export image** in History. Pick a format and save a separate file. To skip the save dialog, turn on **Save to Pictures** before choosing the format. The option applies to standard exports until you turn it off or quit BNO. Repeated exports keep both copies under **Pictures/BNO**. Conversion runs in the background. Standard exports omit generation settings and keep the original PNG in History.

| Format | Use |
| --- | --- |
| PNG | Lossless image with transparency |
| WebP | Lossless web image with transparency |
| JPEG | Smaller, lossy file. Set JPEG quality before clicking JPEG. The studio remembers your choice. The default is 92. Transparent areas become white. |
| TIFF | Lossless file for editing |
| BMP | Uncompressed bitmap |

## PNG settings

Drop a PNG onto Create. If BNO finds supported metadata, select **Restore PNG settings** to apply it. **Open recipe** accepts a BNO JSON file or a PNG with a BNO recipe or common Forge and AUTOMATIC1111 parameters. Match the checkpoint and LoRAs in your local Library first. Selecting an imported recipe never starts a render. **History → Undo restore** returns to the previous settings.

**History → Export image** keeps generation settings private. **PNG with settings** embeds prompts, seed, dimensions, sampling settings, model filenames, available model hashes and LoRA strengths. Anyone with that file can read those details. Recipes omit directory paths, credentials, source images and masks. Recreate finishing passes and supply additional model components separately. Keep a local History entry to restore more settings. Forge extension parameters may be unsupported.

## First image

1. Let the studio set up its renderer or select another backend in Setup. Choose CPU for compatibility testing on x64. On a multi-GPU system, leave the backend set to auto unless you know the corresponding device names.
2. Choose your own compatible checkpoint or review the [SDXS model card](https://huggingface.co/concedo/sdxs-512-tinySDdistilled-GGUF) and terms before downloading the optional 683 MB draft model. The card declares OpenRAIL++. Use SDXS with one step, CFG 1, automatic sampling and a 512 × 512 canvas. Its tiny architecture favors drafts. Use a matching standard SD checkpoint for typical artist LoRAs and image editing. When you switch away from SDXS with its default sampling settings, BNO switches to 24 steps and standard guidance.
3. In Create, enter a prompt and generate. By default a completed PNG has no embedded prompt or private filesystem paths. Keep your project history for the settings.
4. To adapt an image, select a source image and a mask matching either the source dimensions or the output canvas. White requests changes and black protects the original. Gray feathers the transition. For matching canvas dimensions, the adapter restores protected pixels after decoding so even VAE reconstruction cannot alter those areas. Changing the canvas size resizes the source.
5. To select objects manually, choose a compatible detector and detect on the source image. The editor imports up to 32 editable rectangles. ADetailer can instead use automatic masks, including silhouettes with the Person detector.


### Compatibility

| System | Setup downloads | Observations |
| --- | --- | --- |
| Linux x64 | CPU, Vulkan, CUDA 12 | CPU release launched on Debian 13. The official builds target Ubuntu 24.04. GPU testing remains open. |
| Windows x64 | CPU, Vulkan, CUDA 12 with runtime | CPU and Vulkan archive contents and checksums inspected. Windows execution remains open. |
| macOS arm64 | Metal | Upstream artifact exists. OS compatibility and execution remain open. |

Vulkan requires a compatible graphics driver. Choosing an explicit backend requires a renderer built for it. On unsupported platforms, the menu omits downloads. A manually supplied local executable must be trusted and implement the pinned CLI. The app does not verify manually supplied executables.

Use SafeTensors or GGUF files. Do not rename arbitrary files to these extensions. The standard SD workflow expects a [full checkpoint](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/sd.md). Some newer architectures use a separate diffusion model with matching VAE and text encoder files. The slots available to the adapter are CLIP-L, CLIP-G, T5-XXL and LLM. Use a complete file for checkpoints instead of a directory of raw Diffusers files. In particular, the tested SD 1.5 standalone Diffusers UNet was rejected by this renderer. Verify each model combination before relying on it.

### Anima setup

Select the base in **Create**. For a supported Anima SafeTensors file such as Nova Anime AM, BNO checks the model header for the text encoder and VAE. A complete model needs no setup. For a split model, **Set up Anima** lists the missing download size. Hover for the list of files and review [the source and terms](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101) before clicking. Queue shows progress and lets you cancel. Once the files are ready, generate or retry the failed job.

BNO checks its models folder, the folder beside the base, and sibling `text_encoders` and `vae` folders. It reuses matching files after verifying their size and SHA-256. The [renderer guide](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/docs/models/anima.md) specifies Qwen 3 0.6B Base for text and the Qwen Image VAE for decoding. Both files together are 1.45 GB.

You can choose your own files in **Create → Performance → Separate weights**. Use **LLM** for `qwen_3_06b_base.safetensors` and **VAE** for `qwen_image_vae.safetensors`. Your selections take priority. BNO attaches automatic choices only to the current render. GGUF and other model families retain their manual setup. For the first test, leave the LoRA stack empty. An SDXL LoRA may have no effect on Anima.

### When the engine cannot match a LoRA

Check the family by **Base model**. Similar names can hide different architectures. For example, Nova Anime XL uses SDXL weights and Nova Anime AM uses Anima. Choose **Switch base** beside a mismatched LoRA to see related local checkpoints. You can still choose **Try anyway**.

Open **Queue** to see the LoRA name and its position in the original stack. **Retry without LoRA #1** skips the first LoRA for a new render. If several were active, **Retry without LoRAs** tests the base alone. **Retry** repeats the original job unchanged. These actions preserve your stack in Create. Set an individual strength to zero there to leave it out of subsequent renders.

To compare with another app, use the same model and LoRA versions. Within that app, hold the seed and prompt fixed and change only the LoRA strength between zero and the desired value. [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/blob/5c522f21e1217778457498d3ffa8f7d6a532cdf4/extensions-builtin/sd_forge_lora/networks.py#L26-L123) can remap some Anima layers or log a mismatch and continue without the LoRA. Look for a log entry reporting how many keys it loaded. [BNO’s renderer](https://github.com/leejet/stable-diffusion.cpp/blob/400a53052b71177602590abfb33f8a39829d7d0a/src/dgl/models/lora.cpp#L112-L142) stops if a required LoRA has no matching targets.

For split Anima SafeTensors checkpoints, BNO translates flat Kohya names for matching adaptive layer normalization weights into the renderer’s dotted names. This requires matching layer names and dimensions. The temporary copy keeps the tensor data unchanged and takes extra disk space during generation. This cannot convert SDXL weights to Anima.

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

The 0.2 development checks used the pinned Linux x64 CPU renderer. A four-step 128 × 128 SD 1.5 LCM run applied all 834 adapter tensors. A separate two-step render ran one more step at 192 × 192. ControlNet loaded all 340 tensors from the pinned SD 1.5 Canny conversion and produced a 128 × 128 image. RealESRGAN x4plus enlarged a 128 × 128 image to 512 × 512. The Rust integration test `face_after_render_and_preserve_original` ran a 256 × 256 SD 1.5 image edit from the portrait fixture, detected a face and ran a masked refinement. It verified an unchanged corner and a changed result alongside a separate original. Other checks exercised legacy jobs, cancellation, family conflicts, output limits, control arguments, local resampling and preview isolation. The tests measure functional behavior. SDXL LCM, GPU timing and visual quality still require evaluation. Test weights and images remain outside the repository.

## Welcome and choice

**Set up for me** is optional. Choose Anime, Photos or Illustration. The first suggestion uses SD 1.5 on machines reporting less than 8 GiB free graphics memory or where that figure is unavailable. You can choose SDXL instead. BNO checks enabled Civitai sources for monthly downloads and tries known versions when a search has no suitable results. The goal tags and model names go to the provider. The prompt stays on your device.

Review the model, optional LoRA, size, folder and creator terms before confirming. The selected folder receives a BNO directory with Checkpoints and LoRAs subfolders. BNO verifies each installed file before adding it to Create. Edit your prompt while the queue runs. If you select other models in the meantime, BNO keeps your selection. If the base download fails, the dependent LoRA is canceled. See Queue for details.

Recommendations use stricter compatibility criteria than manual selections. Discover and Add folder remain available. You can choose related LoRAs or files with missing metadata. Across different architectures, use **Try anyway** to acknowledge the risk for that pairing. A LoRA may have a weaker effect, have no effect or fail to load. BNO still verifies downloads and a render still requires the files the engine needs.

## Variations

Highlight words in the positive prompt, then open **Variations** or press Ctrl+Shift+G. Type each replacement on its own line. If the words occur more than once, check the occurrence. Review the resulting prompts before generating. BNO never chooses replacement text for you. A set contains at most 12 images. Seeds and LoRA strength have their own comparison modes.

Locked values come from when you opened Variations. Unlock a setting to follow subsequent changes in Create. Locking composition keeps the sampling settings, source image and effects. A different prompt can change the layout even at the same seed. Each render has its own recipe in History. BNO estimates time from at least two comparable completed runs and queues one render at a time.

Ctrl+Enter starts a render in Create. Ctrl+S exports a PNG of the selected result in Create or History. Use Export to choose another format.
