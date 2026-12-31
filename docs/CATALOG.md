# Model discovery and local files

Use **Search online** in Discover to fetch the first 24 matches from each enabled Civitai catalog. The map and list include separate model versions. The field also filters cached results as you type. Use `@name` to search creators and `#tag` to search tags. Plain terms filter locally across names, tags, creators, trigger words, versions, families and sources. Some provider matches use different ranking or alias rules. Clear the field to inspect the full cached set.

| Source | Access in this build |
| --- | --- |
| Civitai | Search, optional safe preview, version details, creator permissions, verified install when eligible |
| Civitai.red | Separate search and token. Identical SHA-256 values share one entry with secondary source links |
| Tensor.Art and TensorHub | Open an encoded provider search and import authorized local files. No credential sharing or automated downloads |

Tokens are supplied separately for the chosen host. The API client restricts requests to HTTPS and checks the first download host and path. Reqwest strips authorization when following a redirect to a different host. The delivery host list is intentionally narrow. A new delivery host may require an update. The image browser requests safe catalog results. Previews require a provider image marked level 1 and have byte and pixel limits. These labels depend on provider accuracy. Check each creator's current terms before use.

## Installation and recovery

- An eligible public weight must have a successful provider scan, a SafeTensor record, a known size up to 128 GiB and a SHA-256 digest. Restricted, ambiguous and unsupported records can still link back to the creator.
- The installer checks free space and streams into a locked partial file. Retrying a partial transfer requests a byte range only with a strong ETag. The same validator and exact range must be returned. Responses without strong validators restart from byte zero. Cancellation is checked between reads, so a stalled request can take until the network timeout to stop.
- The worker verifies size, SHA-256, tensor offsets, shapes, data lengths and model type before publishing a digest-based filename. It never executes model scripts or replaces an existing file. The app records the resulting path together with its source details. A digest confirms agreement with the provider's metadata. Model quality, suitability and creator identity require independent judgment.
- Import a file or a folder in place. Existing subfolders need no renaming. A folder scan skips nested links, incomplete downloads and unsupported files. It validates SafeTensor headers and checks the fixed header of local GGUF v2/v3 files. Full GGUF interpretation is delegated to the renderer. A scan groups possible duplicate files by size, then three small byte windows, and confirms matches by hashing the full contents. Unrelated weights avoid this last pass. Files imported in separate scans can remain distinct until their containing folder is scanned together.
- Family labels are hints. Unknown and closely related variants return uncertain compatibility. Support for a model also depends on the selected engine and its auxiliary weights.

## Reproducible checks

Run from the project root on the pinned Rust 1.95.0 toolchain.

```sh
cargo test --locked --lib catalog::tests
cargo test --locked --release --lib catalog::tests::search_timing -- --ignored --nocapture
cargo test --locked --release --lib catalog::tests::live_civitai_install -- --ignored --nocapture
```

The last test uses the network. It checks that the two services advertise the same public LoRA, installs [version 87153](https://civitai.com/models/82098?modelVersionId=87153) into temporary storage and reindexes it. Rankings, permissions and availability can change. No third party weights are included in the repository.

During the Linux x86_64 release run, 10 offline tests and both explicit checks passed. Each host returned 179 eligible or link-only version rows and they merged into 181 entries. The installer verified 9,547,795 bytes. Interruption, cancellation, corrupt data, a staging link and a changed file were exercised using local test inputs. Remote resume with a real ETag and Windows file locking remain unverified.

A shared Linux guest reporting an AMD EPYC 9V74 and four CPU cores of quota filtered 10,000 synthetic entries in 3.55 ms on first use, including index construction. Across 200 warm queries the median was 0.41 ms and the 95th percentile was 1.30 ms. The measurement covers filtering only. It excludes drawing, downloads, generation and training.

## References

- [Civitai model API implementation](https://github.com/civitai/civitai/tree/3134602d53325e23fb2534637dcd6d2cff91c45a/apps/feed-go/internal/v1models)
- [Tensor.Art search](https://tensor.art/opensearch.xml) and [TensorHub search](https://tensorhub.art/opensearch.xml)
- [SafeTensor metadata 0.6.2](https://docs.rs/safetensors/0.6.2/safetensors/tensor/struct.Metadata.html)
- [Reqwest 0.12.28 redirect behavior](https://docs.rs/reqwest/0.12.28/src/reqwest/redirect.rs.html)

## Headless layout checks

```sh
cargo test --locked --release --bin bop-not-slop screens:: -- --ignored --nocapture --test-threads=1
```

The capture test draws the actual egui meshes at 1360 × 850 and 900 × 620. It writes PNGs to `bop-screens` under the system temporary directory. Set `BOP_SCREEN_DIR` to choose another output directory. Setting `BOP_SCREEN_ONLINE=1` adds a populated Discover map using a live public Civitai metadata request with previews off.

The timing test uses a separate local dataset of 10,000 synthetic records and reports 100 warm frames for both Map and List. It measures CPU work through egui tessellation and excludes rendering, operating system window creation and GPU presentation. The screenshot rasterizer is compiled only for tests.
