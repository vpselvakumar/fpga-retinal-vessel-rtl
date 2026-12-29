# Bit-exact RTL implementation of a training-free retinal vessel segmentation pipeline

Verilog RTL, testbench, Vivado scripts and bit-accurate Python models for the paper:

> V. Selvakumar and C. Akila, "Bit-Exact RTL Implementation and FPGA Evaluation of a Training-Free Retinal Vessel Segmentation Pipeline with Approximate Frangi Arithmetic," *(journal, year — to be added after acceptance)*.

The complete pipeline is written in synthesisable Verilog-2001, with no processor core and no high-level synthesis:

```
RGB+FOV+GT ─► LOAD ─► NORM ─► ERODE ─► INIT ─► PEEL ─► CLAHE ─► FRANGI ─► PCT ─► HYST ─► SMALL ─► METRICS ─► mask + V + counters
              green   min-max  FOV ×8   mean    border   8×8 tiles  σ 1…3     74/96   4-conn   8-conn    TP/TN/FP/FN
                                        fill    inpaint  clip 2.0   β 0.3     pct     CCL      < 60 px
```

A bit-accurate Python model defines the expected output of every stage. The RTL is accepted only when its prediction mask, 16-bit vesselness map and confusion counters are identical to the model's for every image.

## Main results

| Image set | Images | Bit-exact (exact / C3) | F1, exact RTL | F1, C3 RTL |
|---|---|---|---|---|
| DRIVE test (01–20) | 20 | 20/20 · 20/20 | 0.7367 | 0.7380 |
| STARE | 20 | 20/20 · 20/20 | 0.7020 | 0.6954 |
| DRIVE training (21–40) | 20 | 20/20 · 20/20 | 0.7161 | 0.7162 |

Post-route results (AMD Artix-7 XC7A200T-1, out of context, 128 × 128 buffers, 100 MHz constraint):

| Design | LUTs | FFs | BRAM | DSPs | Fmax (MHz) | Power (W, vectorless estimate) |
|---|---|---|---|---|---|---|
| Exact | 11,925 | 10,715 | 148.5 | 158 | 101.0 | 0.623 |
| C1 | 9,995 | 8,173 | 148.5 | 98 | 101.9 | 0.519 |
| C2 | 11,621 | 9,280 | 133.5 | 77 | 105.1 | 0.505 |
| C3 | 11,467 | 8,970 | 133.5 | 77 | 108.6 | 0.497 |

At 100 MHz a 565 × 584 frame takes 24.07 M cycles (240.7 ms) in RTL simulation. The design has **not** been run on a physical board; see Section 4.5 of the paper for the memory organisation.

## Folder layout

| Path | Contents |
|---|---|
| `rtl/drive_vessel_top.v` | Top level: sequencer, frame buffers, memory multiplexing; parameters `W`, `H`, `AX_MODE` |
| `rtl/grid_stream.v` | Streaming 3×3 engines: FOV erosion cascade and onion-peel inpainting cascade |
| `rtl/pre_engines.v` | Min–max normalisation; mean fill before inpainting |
| `rtl/clahe_engine.v` | OpenCV-compatible CLAHE (REFLECT_101 padding, clipping, redistribution, bilinear interpolation) |
| `rtl/frangi_engine.v` | Separable Hessian (33-tap MAC, H and V passes), eigen-analysis, vesselness, maximum over σ; approximation hooks |
| `rtl/frangi_rom.v` | **Generated** kernel and exponential ROMs (`python/gen_tables.py`) |
| `rtl/pct_engine.v` | Exact `numpy.percentile` (linear) from a 65,536-bin histogram |
| `rtl/ccl_engine.v` | Two-pass union–find connected-component labelling (hysteresis, small-object removal) |
| `rtl/metrics_engine.v` | TP/TN/FP/FN counters and output stream |
| `rtl/common.v` | RAM, dividers, pipelined integer square root |
| `tb/tb_drive.sv` | xsim testbench: streams images, writes predictions, metrics and per-stage cycle counts |
| `python/gen_tables.py` | Fixed-point kernel and ROM tables shared by RTL and model |
| `python/hw_model.py` | Bit-accurate golden model of the exact design |
| `python/approx_explore.py` | Bit-accurate models of the approximate designs (A1–A7, C1–C3) |
| `python/float_reference.py` | Floating-point reference pipelines (proposed and baseline) |
| `python/prepare_drive.py` | DRIVE / STARE → simulation input files |
| `python/software_results.py` | Floating-point and fixed-point results, statistics |
| `python/compare_results.py` | RTL vs model (bit-exact check), tables, latency |
| `scripts/` | Simulation (`run_sim.bat`, `run_sim.sh`, `run_all_verification.bat`), project creation and implementation (`impl.tcl`) |
| `results/` | Verification logs, per-image metrics, per-stage cycle counts, implementation summaries |

## Requirements

* AMD Vivado 2025.2 (the free edition is sufficient for simulation and for the Artix-7 implementation)
* Python ≥ 3.9 with `numpy scipy scikit-image opencv-python pandas matplotlib pillow`

## Datasets

The datasets are **not** included. Download them from their original providers and cite them:

* DRIVE — J. Staal et al., IEEE Trans. Med. Imaging 23(4), 2004.
* STARE — A. Hoover et al., IEEE Trans. Med. Imaging 19(3), 2000.

## How to reproduce

1. Prepare the simulation input (example for the DRIVE test set):
   ```
   python python/prepare_drive.py --drive path/to/DRIVE.zip --split test --out data_test
   ```
   Use `--split training --out data` for the training images and `--stare path/to/stare --out data_stare` for STARE.
2. Floating-point and fixed-point software results:
   ```
   python python/software_results.py --data data_test
   ```
3. RTL simulation and bit-exact verification (Windows, from a Vivado 2025.2 command prompt):
   ```
   scripts\run_all_verification.bat 5 6
   ```
   Tasks: 1 DRIVE training exact, 2 STARE exact, 3 DRIVE training C3, 4 STARE C3, 5 DRIVE test exact, 6 DRIVE test C3. Each task prints `ALL BIT-EXACT` when the RTL matches the model on every image. A full-resolution image takes about 18–25 minutes of simulation on a desktop PC.
4. Approximate-design study (models only):
   ```
   python python/approx_explore.py --data data_test --images 0
   ```
5. Synthesis and implementation (out of context, 128 × 128 buffers); set `AX` to 0 (exact) or 1–3 (C1–C3):
   ```
   set AX=3
   vivado -mode batch -source scripts/impl.tcl
   ```

## Licence

MIT, see `LICENSE`. The datasets keep their own terms of use.

## Note on tools

An AI assistant (Claude, Anthropic) helped write and debug parts of the code; all designs were simulated, implemented and verified by the authors (see the declaration in the paper).

## How to cite

See `CITATION.cff`, or cite the paper above together with the Zenodo DOI of this release.
