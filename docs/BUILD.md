# Fast desktop builds

BNO uses Rust 1.95.0 from `rust-toolchain` and the dependency versions in `Cargo.lock`. Keep the same Cargo target directory between edits. The studio, captioning runtime, model weights and training worker have separate lifecycles. A UI change does not require rebuilding the trainer or downloading weights.

## Local loop

Run these commands from the repository root with Bash or Git Bash. Native Windows builds use the MSVC toolchain with the Windows SDK. Start Git Bash from a Visual Studio developer shell or set `RC` to the absolute path of the SDK's x64 `rc.exe`. A Windows GNU cross build needs the matching linker and resource compiler. Set `WINDRES` to its path if necessary.

| Command | When to use it |
| --- | --- |
| `bash scripts/check.sh quick` | Format and type checks across all targets after an edit. No final executable link. |
| `bash scripts/check.sh test` | Clippy with warnings denied and all default tests during development. |
| `bash scripts/check.sh preview` | Build the incremental desktop preview with optimized dependencies. |
| `bash scripts/check.sh release` | Format, lint, run the default release tests and build the optimized app. |
| `bash scripts/check.sh screens` | Render the seven workspaces offline at two sizes into `target/bno-screens`. |

The first build of each profile compiles its own dependencies. Compare warm builds within the same profile. The preview executable is under `target/preview` and the optimized one under `target/release`. The build timing report lives under `target/cargo-timings`. If set, `CARGO_TARGET_DIR` replaces the default target directory. Run only one Cargo command per target directory at a time to avoid waiting on the same lock.

Run the relevant opt-in checks in [verification](VERIFICATION.md) before publishing. Reuse verified weights for repeated model tests, then check fresh installation separately. The default suite excludes large network downloads and real GPU jobs.

## CI and release files

The desktop workflow uses separate Linux and Windows runners for pull requests, pushes to main and manual runs. Each runner checks and builds once. Only manual runs prepare review artifacts, verify the bytes against the build and save checksums. Caches are keyed by runner, architecture, profile, toolchain, manifest and lockfile. Superseded automatic runs can be canceled. The manual run can include offline screenshots.

GitHub Actions artifacts are for review. Only a manual dispatch against an existing version tag with the **attach** option enabled can add desktop assets to its existing GitHub Release. The tag must match the package version, including the leading v. The upload leaves existing assets in place and will fail on duplicate names. It does not create a release or update the downloads branch. Publish the notices and corresponding worker sources alongside the apps as described in [the distribution checklist](UPDATES.md).

### Local artifact verification

For a manual build, bring the checked Windows and Linux executables into a clean folder named `dist/desktop`. Name them as below. Python 3 is used only for this maintainer check. The app itself has no Python dependency.

```sh
set -e
bash scripts/verify-desktop.sh dist/desktop/BopNotSlop.exe > dist/desktop/SHA256SUMS.txt
bash scripts/verify-desktop.sh dist/desktop/BopNotSlop-Linux-x64 >> dist/desktop/SHA256SUMS.txt
bash scripts/verify-desktop.sh --manifest dist/desktop
```

The verifier checks x64 ELF executable segments and the x64 Windows GUI subsystem and resources. The app-only manifest must contain exactly the two desktop checksums. Use a separate checksum list for distributions containing workers and notices. Hashes detect changes in transit. They do not sign the programs or confirm native launch behavior.

To attach the verified pair manually to a matching release, replace the example tag with the intended version and run the following from a trusted checkout.

```sh
gh release upload v0.3.0 dist/desktop/BopNotSlop.exe dist/desktop/BopNotSlop-Linux-x64 dist/desktop/SHA256SUMS.txt
```
