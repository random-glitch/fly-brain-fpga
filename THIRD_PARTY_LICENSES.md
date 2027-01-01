# Third-Party Licenses, Data, and Credits

## FlyWire Adult *Drosophila* Connectome (v783)

The FlyWire v783 connectome data is **not redistributed** in this repository. Download it using `tools/fetch_data.py` under the FlyWire community guidelines (<https://flywire.ai/guidelines>, CC BY-NC 4.0 for v783).

- Dorkenwald et al. (2024), *Neuronal wiring diagram of an adult brain*, Nature 634:124–138.
- Schlegel et al. (2024), *Whole-brain annotation and multi-connectome cell typing of Drosophila*, Nature 634:139–152.

## Upstream Reference Models (MIT License, External Downloads)

- **Shiu et al. (2024), Nature 634:210** — [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (MIT License).
- **Asis (2026), arXiv:2611.09930** — [AllMites/neuroplasticfly](https://github.com/AllMites/neuroplasticfly) (MIT License).

## Board Reference Design (External, Not Redistributed)

- **Storey Peak Platform Designer reference (`system.qsys`):** the DDR3 settings for this board come from [ruurdk/pp-sp-reference-design](https://github.com/ruurdk/pp-sp-reference-design), a fork of Jan Marjanovic's OTMA bring-up. It has no top-level open-source licence, so neither it nor the two systems derived from it (`aa_sys.qsys`, `aa_sys1333.qsys`) are included here. Generate them from your own checkout (see [`docs/live-brain-results.md`](docs/live-brain-results.md)).

## Related Hardware Prior Art (Cited, Not Redistributed)

- **Loihi 2 whole-brain simulation:** arXiv:2508.16792.
- **FPGAFly:** Ziyang Ye, arXiv:2610.38118 (*FPGAFly: A 166.7k-Neuron Fruit-Fly Connectome on One FPGA via Deferred Spike Expansion and Shared-Codeword States*).
- **FPGA-FlyBrain:** `goldengrape/FPGA-FlyBrain`.
