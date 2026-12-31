# Preview verification

These results are from a shared Debian 13 x64 environment with a four CPU quota and 16 GiB memory limit. Other compiles and inference jobs ran concurrently. Times can vary substantially. The test machine had no GPU available for native performance measurements.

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
