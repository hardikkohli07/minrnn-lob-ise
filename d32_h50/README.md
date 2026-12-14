# minGRU-F3 d32 (H50): recommended FPGA model

This folder is the hardware package for the **recommended deployment model** from the R16 architecture campaign:
the same minGRU-F3 block as the root package, at a quarter of the cost.

| | Root package (`../hw_export`) | **This package (`d32_h50/hw_export`)** |
|---|---|---|
| Width / hidden | 64 / 128 | **32 / 64** |
| Parameters | 54,531 | **14,979** |
| Streaming weight MACs per new row | 53.3 k | **14.4 k** |
| Weight memory at INT8 / INT16 | 53 / 107 KiB | **14.6 / 29.3 KiB** |
| Horizon / labels | H10, strict forward | **H50, strict forward** |
| Validation (day 7), cross-fitted MCC | 0.194 (H10) | **0.300 (H50)**, same as the 54k baseline at H50 |

Why d32: across 60 architecture variants and 7 training recipes, no change improved the baseline beyond seed noise, while
d32 matched it with about 4x fewer parameters and MACs (Pareto-optimal; see the thesis, section 4.8). The model is a
single-seed result; it will be confirmed with more seeds before it is frozen.

## Run in ISim (Xilinx ISE 14.7)

Run from **this folder** (`d32_h50/`, where `hw_export/` and `isim/` are visible):

```bat
fuse work.tb_minrnn -prj isim/behavioral.prj -o isim_sim.exe
isim_sim.exe -tclbatch isim/run.tcl
```

Look for `PASS 4 rows match golden logits and classes`. Choose rows with `-testplusarg first=1886 -testplusarg count=4`.
The Verilog is identical to `../isim/` except `WIDTH = 32`, `HIDDEN = 64` and `LOG2_WIDTH = 5` (LayerNorm divides by the
width with an arithmetic shift).

## What has been verified

- `python golden.py hw_export`: 11 SHA-256 checksums, all 31,937 row records and 15 inference cases.
- The Verilog model reproduces the golden integer logits and classes exactly (Icarus Verilog 12, `-g2001`) on 56 rows:
  rows 0-2 (first rows of the day, short windows), 97-100, 5000-5039, 18559-18560 (start of stock 4) and 31930-31936 (end of day).
  The same flow also passes on the root d64 package.
- Fixed point against floating point: on all 31,442 full-length windows of day 10, the fixed-point class equals the PyTorch
  class on **99.77 %** of rows; the largest logit difference is 0.0095 (median 0.0030).
- `test_vectors.bin` is byte-identical to the root package (the F3 inputs do not depend on the model).

## Files

Same formats and layout as the root package (16 fractional bits, signed 32-bit words, 64-bit accumulators,
1,024-entry sigmoid LUT, normalisation folded into `weights_embed.mem`, class offsets folded into the head bias). The
H50 class offsets are `[-0.025, 0, -0.025]` (mean of the two validation stock-fold fits), because the H50 classes are almost
balanced. `config.json` records the checkpoint hash, architecture, feature order, normalisation, offsets and formats.

To regenerate: `python d32_h50/export_d32.py /path/to/minrnn-lob` on branch `r16-architecture` of the training
repository (needs the checkpoint `results/r16/checkpoints/R16_d32_s0.pt`, its validation logits, the FI-2010 arrays and
`data_official/day_segments.json`).

## Notes for the RTL implementation

- **Implement the streaming form.** The testbench recomputes a fresh window for every row (about 1.4 M MACs per row
  for d32). Carrying the two recurrent states (64 values each) and the 3-row convolution buffers from row to row needs only
  about 14.4 k MACs per row; in the training repository this persistent-state inference agreed with per-window inference
  on 99.7 % of decisions. Reset the state at every stock/day boundary.
- The F3 features in `test_vectors.bin` are pre-computed. A full system must also compute F3 on the FPGA (logarithms,
  divisions, a previous-row buffer and a 20-row volatility); its cost has not been measured yet.
- Weight memory fits in block RAM at INT8 or INT16; this package uses 32-bit words for exact simulation, so narrowing the
  word width is a separate quantisation step (to be validated with the golden model).
