# Model discovery and local files

Discover presents one popular card per provider model and interleaves the providers' own rankings. Downloads and likes have different meanings across sites. A provider may return fewer eligible entries after visibility, type or safety filters. The grid, map and list share the same library. The filter supports plain search terms, `@creator` and `#tag`.

| Source | Popular feed | Search and access |
| --- | --- | --- |
| Civitai | Most downloaded over the past month | Public model API, first 24 results per request. Search includes individual versions. Eligible files can be installed directly. |
| Civitai.red | Most downloaded over the past month | Separate host and API key. Shared digests are merged. Selecting a platform uses that platform's own file eligibility, link, cover and counts. |
| Tensor.Art | Public Hot Today model listings | Search filters the available recommendations. Open provider search for the rest of the catalog. Save a listing or link an authorized file. |
| TensorHub | Public Hot Today model listings | Independent provider page, search and version details. Save a listing or link an authorized file. |

Open a card for its details, version, terms and available actions. The star saves a favorite. The plus saves a listing. The download arrow opens a review before installation. Use **Filters** to choose platforms or disable automatic refresh and online covers separately. The first visit to Discover starts loading popular listings after the first frame. A new session reuses each platform’s last successful ranking for up to six hours. Use **Refresh** for a new request. Typing previews cached results locally.

In 0.3.0, Discover searches the selected platforms one second after you stop typing. Enter or the search button submits immediately. While the search is pending, the grid distinguishes local results from an online search in progress. Identical requests share work and reuse recent results for 30 seconds. Use **Refresh** to fetch again. Turn off **Filters → Search after a pause** to submit manually. Library, All cached, Favorites, Installed and Saved stay local.

## Using and removing files in Library

Choose **Use in Create** on an installed base model to select it, or on a LoRA to add it to the stack. The action is available on cards, rows and in details. You can review an unfamiliar pairing before generating.

**Uninstall** opens a confirmation with the exact file path. In Create, choose **Uninstall** under Base model or the trash icon beside a LoRA. The × beside a LoRA only removes it from the stack. **Remove listing only** clears the listing and its Create selection while keeping the file. Add the file or its folder again to restore the listing. **Move to Recycle Bin** on Windows or **Move to Trash** on Linux moves that file out of its folder. Other apps using that path will lose access. Saved images and past jobs stay in History. Restore the model to its original path if a saved recipe needs it again.

Finish active work and queued jobs first. BNO refuses folders, symbolic links, and files whose size or modification time changed since indexing. A failed move keeps the library entry. Windows recycling requires a supported local fixed drive. Linux uses the desktop trash service through `/usr/bin/gio`.

## Finding a model

Discover groups versions from the same provider listing on one card. Open the version menu to see all matching releases. Check the family, size and terms of your selection before installing. Different creators’ listings stay separate even if their titles match. Library keeps individual files visible. A completed download in **Queue** offers **Use in Create** or a chance to review a mismatch. Retrying a job after a trial expires asks about the original pair again.

Import reports skipped files. Hover over the notice for examples. BNO keeps a previous library index and preserves damaged data as a separate file before recovery. If no valid copy remains, add the original model folders again. If a drive or folder is inaccessible, reconnect it and retry. Imports made while saving is unavailable are temporary.

Library and Discover remember their own filters when switching tabs during a session. Grid, Galaxy and List use the same filters within each tab. If a family filter leaves an empty result, choose **Show all families** to retain the search and tags. Click a creator or a tag in model details. In **Filters**, choose **All** to require every included tag or **Any** for at least one. Right click a tag or choose **Exclude** to remove matches. Type comma separated tags and press Enter to add them. Click an active chip to clear it. Tag chips use complete names and ignore case. Local SafeTensor imports read explicit ModelSpec tags, author and trigger phrases. Private training tag counts stay out of search.

**Installed** selects indexed files. **Saved** includes starred models and saved listings. **Downloadable** selects eligible direct installs. In 0.3.0, **Exact matches only** limits the results to confirmed matches for the base model in Create. It starts off. **Choose LoRA** searches local files directly in Create. Related types such as Pony and SDXL may give different results. A file without enough information stays selectable. For apparent mismatches, **Try anyway** allows that particular pair in Generate and Live Canvas for the current session. Remove the LoRA or use **Undo trial** to revoke the choice. The engine may reject or ignore incompatible weights. In the 0.2.0 release, clear **Compatible LoRAs** in Library to see unconfirmed matches. These controls do not change training settings.

In 0.3.0, type `dragon #ink @rita -#sketch` and press Enter or pause. The search field keeps `dragon`. The included tag, creator and excluded tag become removable chips below it. Use quotes for multiword tags like `#"line art"`.

Local creator matching accepts partial names. Online searches can send a provider username and included tags to the selected Civitai and Civitai.red services. For **All**, the first tag narrows the request. For **Any**, up to four tags get individual requests. Larger selections use one general search. BNO applies the selected chips, exclusions, availability and compatibility to the returned records locally. Results are limited to the provider pages retrieved. **All cached** searches previously received entries. Tensor searches stay within the current public recommendations.

The app stores reduced thumbnails in the local <code>covers-v1</code> directory with a 96 MiB budget. Clear that directory while BNO is closed to remove cached previews. Model and training image previews use separate work limits so a slow provider cannot block a local preview.

Choose the galaxy icon for slow passive rotation. Grab to stop, drag to orbit, flick to coast, scroll to zoom or double click to reset. Auto rotate returns to one turn every five minutes after the motion settles. Reduced motion stops idle rotation and coasting. Both settings are available in the map’s details panel. The timeline stays fixed.

**Install** queues an eligible verified download. **Add listing to Library** saves a reference. To use that reference in Create, review the creator's terms, obtain the weights if the creator permits it and use **Link model file**. BNO checks the exact version's SHA-256, file size and SafeTensor structure before linking an existing file in place. File paths and contents stay on the computer. When the provider supplies no verified match, the listing stays separate. An authorized model can still be imported independently.

The Tensor integrations read the public, server-rendered model list and individual version metadata from inert JSON. No account session is used. The public listing does not provide an authenticated weight download. Some creators disable downloads. If a page changes, requires sign-in or lacks a suitable file hash, BNO cannot verify that link. Existing local imports remain available.

Civitai tokens are separate for each host and never go to Tensor sites or cover requests. The API client restricts requests to HTTPS and checks the first download host and path. Reqwest strips authorization on redirects to another host. The delivery host list is intentionally narrow. A new delivery host may require an update.

Online covers are restricted to Civitai image level 1 or Tensor covers marked `EVERYONE`. Civitai metadata requests also specify `nsfw=false`. Previews are bounded to 5 MiB and eight million pixels. Provider labels can be wrong. Check each creator's current terms before use.

## Installation and recovery

- An eligible public weight must have a successful provider scan, a SafeTensor record, a known size up to 128 GiB and a SHA-256 digest. Restricted, ambiguous and unsupported records can still link back to the creator.
- The installer checks free space and streams into a locked partial file. Retrying a partial transfer requests a byte range only with a strong ETag. The same validator and exact range must be returned. Responses without strong validators restart from byte zero. Cancellation is checked between reads, so a stalled request can take until the network timeout to stop.
- New downloads use the model name, version and first 12 characters of the file hash, for example `Nova Anime AM - v9.0 2B [1e8fe34b9c7b].safetensors`. BNO shortens long names and removes characters that cause problems on Windows. Earlier `bns-…` files stay in place so saved projects continue to work. If a listing changes names, BNO can reuse a matching file in the same directory after verifying its full hash.
- The worker verifies size, SHA-256, tensor offsets, shapes, data lengths and model type before publishing or reusing a file. It never executes model scripts or replaces an existing file. The app records the resulting path together with its source details. A digest confirms agreement with the provider's metadata. Model quality, suitability and creator identity require independent judgment.
- Import a file or a folder in place. Existing subfolders need no renaming. A folder scan skips nested links, incomplete downloads and unsupported files. It validates SafeTensor headers and checks the fixed header of local GGUF v2/v3 files. Full GGUF interpretation is delegated to the renderer. A scan groups possible duplicate files by size, then three small byte windows, and confirms matches by hashing the full contents. Unrelated weights avoid this last pass. Files imported in separate scans can remain distinct until their containing folder is scanned together.
- Family labels are hints. Unknown and closely related variants return uncertain compatibility. Support for a model also depends on the selected engine and its auxiliary weights.

## Reproducible checks

Run from the project root on the pinned Rust 1.95.0 toolchain.

```sh
cargo test --locked --lib catalog::
cargo test --locked --bin bop-not-slop discover::
cargo test --locked --release --lib catalog::tests::search_timing -- --ignored --nocapture
cargo test --locked --lib catalog::tests::live_ -- --ignored --nocapture
```

The last command uses the network. It checks all four feeds, one cover per source and the provider hashes for two public Tensor model versions. It also checks that the two services advertise the same public LoRA, installs [version 87153](https://civitai.com/models/82098?modelVersionId=87153) into temporary storage and reindexes it. Rankings, permissions and availability can change. No third party weights are included in the repository.

In the 0.2.0 Linux x64 development checks, 17 offline catalog tests passed. The live popularity test returned 23 cards each from Civitai and Civitai.red, 31 from Tensor.Art and 25 from TensorHub before cross-provider deduplication. One provider-rated cover per platform loaded. Two public Tensor detail pages returned verified SHA-256 values for the expected file sizes. No Tensor weights were downloaded. File linking and mismatches were tested using synthetic SafeTensor files.

In the earlier Linux x86_64 release run, 10 offline tests and both explicit checks passed. Each host returned 179 eligible or link-only version rows and they merged into 181 entries. The installer verified 9,547,795 bytes. Interruption, cancellation, corrupt data, a staging link and a changed file were exercised using local test inputs. Remote resume with a real ETag and Windows file locking remain unverified.

A shared Linux guest reporting an AMD EPYC 9V74 and four CPU cores of quota filtered 10,000 synthetic entries in 3.55 ms on first use, including index construction. Across 200 warm queries the median was 0.41 ms and the 95th percentile was 1.30 ms. The measurement covers filtering only. It excludes drawing, downloads, generation and training.

## References

- [Civitai model API implementation](https://github.com/civitai/civitai/tree/3134602d53325e23fb2534637dcd6d2cff91c45a/apps/feed-go/internal/v1models)
- [Tensor.Art public models](https://tensor.art/models) and [terms](https://tensor.art/about/terms-of-service-new)
- [TensorHub public models](https://tensorhub.art/models) and [terms](https://tensorhub.art/about/terms-of-service-new)
- [Tensor.Art search](https://tensor.art/opensearch.xml) and [TensorHub search](https://tensorhub.art/opensearch.xml)
- [SafeTensor metadata 0.6.2](https://docs.rs/safetensors/0.6.2/safetensors/tensor/struct.Metadata.html)
- [Reqwest 0.12.28 redirect behavior](https://docs.rs/reqwest/0.12.28/src/reqwest/redirect.rs.html)

## Headless layout checks

```sh
cargo test --locked --release --bin bop-not-slop screens:: -- --ignored --nocapture --test-threads=1
```

The capture test renders the actual egui meshes at 1360 × 850 and 900 × 620. It saves PNGs under <code>bop-screens</code> in the system temporary directory, or in <code>BOP_SCREEN_DIR</code> if set. Set <code>BOP_SCREEN_ONLINE=1</code> to test all four live feeds, visible cover downloads, grid details and a compact view reopened from the cache. Keep provider screenshots local.

The timing test uses a separate local dataset of 10,000 synthetic records and reports 100 warm frames for Grid, Galaxy and List. It measures CPU work through egui tessellation and excludes rendering, operating system window creation and GPU presentation. The screenshot rasterizer is compiled only for tests.
