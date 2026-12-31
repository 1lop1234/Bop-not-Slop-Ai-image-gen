# Native LoRA worker notices

The standalone Bop trainer modifies [Plakat 7.21.0](https://github.com/vulogov/plakat/tree/a7c8622dda893a3ce406f8ea1f951c658cc7fb13) by Vladimir Ulogov, distributed under the [Unlicense](PLAKAT.txt). Its training code includes modified portions of [Candle 0.10.2](https://github.com/huggingface/candle) from Hugging Face under the [Apache License 2.0](CANDLE.txt). The Bop changes dated December 31, 2026 implement FP32 CPU training, cached caption conditioning, and an encoder loading path that skips the unused inference UNet.

A transitive dependency, [neurons 2.6.2](https://crates.io/crates/neurons/2.6.2), is licensed under the [GNU General Public License version 3](GPL-3.0.txt). The packaged Bop trainer executable is provided under GPL version 3. This applies to the separate native worker. Each upstream source retains its own copyright and terms. The worker has no warranty, including any implied warranty of merchantability or fitness for a particular purpose.

Keep these notices and the matching trainer-source.tar.gz available with any distribution of the Bop trainer. That archive includes the worker source, patch, scripts and dependency sources with their licenses. Model weights are separate and subject to their respective creators' terms.
