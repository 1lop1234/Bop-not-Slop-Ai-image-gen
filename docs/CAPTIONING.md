# Local captions

Open **Setup → Captioning** to review terms and install the models you want. You can also choose a mode from the **WD14** menu above your training images. The optional engines run locally on Windows x64 or Linux glibc x64. Downloads require a network connection. Neither engine uploads images or captions.

| Mode | What it uses | What to review |
| --- | --- | --- |
| WD14 | Illustration tags, with optional sentence templates | Check the threshold and Learn, Describe and Ignore rules. |
| Detailed | SmolVLM 500M Instruct | Check identities, actions, spatial relationships and invented details. |
| Hybrid | A SmolVLM description followed by eligible WD14 tags | Tag rules affect only the appended tags. Check the sentence separately. |

Choose **Suggest** to process the selected visible images, or all visible images when there is no selection. Excluded images are skipped. Hover to preview, click to edit, or use **Accept missing** to apply suggestions to images without an existing caption. The original image and text files stay untouched. Changing a goal requires new vision suggestions. Existing edits remain in your project.

## Filter the grid

- **Search captions** finds a text fragment in the current caption.
- **Include tags** accepts up to 32 comma separated tags. Choose **All** or **Any**. **Exclude tags** takes precedence. Tag matching ignores case and treats underscores as spaces.
- Tags come from the current comma separated caption and WD14 results above the active threshold. **Detected tags** requires a qualifying WD14 detection. Unapproved vision descriptions remain separate from the current caption.
- **Selected only** and **Missing** narrow the grid further. Filters govern suggestions and visible bulk actions. Your training run still includes every image you have not explicitly excluded.

## Engine and storage

The app verifies the [SmolVLM 500M Instruct Q8 model and projector](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/tree/72e986006ef53e37cdd3f6d4241c90b0f01df376) under Apache 2.0 and the [llama.cpp b13845 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13845) under MIT. The optional download is roughly 571 MB on Linux or 574 MB on Windows. Allow 128 MiB of additional working space. Hybrid also requires WD14.

The captioner runs one offline process per uncached image. It receives a temporary, oriented PNG thumbnail and a fixed prompt specific to the goal. The temporary directory is cleaned up at the end of a batch. Each process has a 150 second limit. The caption cache under the workspace's `tags` directory is keyed by content, model, engine, goal and prompt. To clear cached suggestions, close BNO and remove only the corresponding cache folder. Approved edits are saved separately in your project.

## Verification

Rust 1.95.0 tests cover goal prompts, output size limits, malformed engine archives, filter combinations, explicit approvals, and cache invalidation. A Linux x64 test loaded the two pinned GGUF files, ran the native captioner on a portrait and returned a relevant description. Windows archive verification and extraction were checked on Linux. Native Windows execution, additional hardware and caption quality across datasets still need validation.

To run the opt-in test, set `BNO_VISION_ROOT` to a disposable workspace with `sample.png` and both pinned release archives, the model and the projector in `engines/smolvlm-72e9860-b13845`. Run `cargo test --locked --lib vision::tests::real_caption -- --ignored --exact --nocapture`.
