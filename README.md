# minGRU-F3 for Xilinx ISE

> **Recommended model for implementation: [`d32_h50/`](d32_h50/README.md)** — the same minGRU-F3 block at width 32 (14,979 parameters, about 4x fewer weights and MACs) with the same accuracy as the 54k model at H50. The root package below (width 64, H10) stays as the original verified reference; both share the input vectors, formats and testbench flow.

Run the trained FI-2010 minGRU-F3 model in Xilinx ISE 14.7 ISim. This package contains the full two-block fixed-point behavioral model, a self-checking Verilog testbench, and 31,937 input and output rows from held-out day 10. FPGA synthesis and board programming require a separate hardware implementation.

## Run on another laptop

Clone this repository or download it using **Code → Download ZIP**. Open the ISE Design Suite command prompt and change into the extracted repository root, where `hw_export/` and `isim/` are visible. On Linux, use a terminal with the ISE 14.7 environment loaded.

**Windows**

```bat
fuse work.tb_minrnn -prj isim/behavioral.prj -o isim_sim.exe
isim_sim.exe -tclbatch isim/run.tcl
```

**Linux**

```sh
fuse work.tb_minrnn -prj isim/behavioral.prj -o isim_sim
./isim_sim -tclbatch isim/run.tcl
```

The default check compares four rows against the recorded integer logits and classes. Look for `PASS 4 rows match golden logits and classes`. For a different range, append `-testplusarg first=1886 -testplusarg count=4`. Rows are zero-based. `first=0` and `count=31937` cover the full day and can take substantially longer. See the [ISim User Guide](https://docs.amd.com/api/khub/documents/2TsVLwjZqh9OVNV0uCN2oQ/content) for the command-line options.

## Export files

| File in `hw_export/` | Contents |
| --- | --- |
| `config.json` | Checkpoint identity, dimensions, feature order, number formats, normalization, offset provenance, and test-day segment boundaries |
| `weights_wz.mem`, `weights_wh.mem` | Gate and candidate projections and biases for both minGRU layers |
| `weights_embed.mem`, `weights_conv.mem`, `weights_down.mem`, `weights_norm.mem` | Input embedding, causal convolutions, residual projections, and LayerNorm parameters |
| `weights_out.mem` | Head weights and bias with the class offsets folded in |
| `sigmoid_lut.mem` | 1,024 signed fixed-point words for the gate and negative candidate branch |
| `test_vectors.bin` | 31,937 rows × 54 F3 features, little-endian signed 32-bit words, row-major, no header |
| `golden_outputs.csv` | Window length, adjusted integer logits, and predicted class for each input row |
| `SHA256SUMS.txt` | SHA-256 hashes for all 11 data and configuration files |

The export uses 16 fractional bits. Stored inputs and parameters are signed 32-bit words. Verilog uses signed 64-bit intermediates and logits. Divide a stored logit by 65,536 for its real-valued score. Class IDs 0, 1, and 2 mean up, stationary, and down. Ties use the lowest class ID.

The input is causal F3 features before z-scoring. The checkpoint's training mean and standard deviation are folded into the embedding. LayerNorm remains in the model because its statistics depend on the current activation. The class offsets `[1.25, 0, 1.125]` are the average of the two validation stock-fold fits. The simulator uses a fresh recurrent state and causal convolution padding per window, with up to 100 rows from the same stock segment. The first 99 rows of each segment use shorter windows. The source workspace uses inferred stock boundaries for day 10.

## Verify or regenerate

On Linux, run `cd hw_export && sha256sum -c SHA256SUMS.txt`. From the repository root, `python golden.py` also checks the hashes, validates every row record and compares 15 inference cases. This Python check requires NumPy. ISim runs directly from the export files.

To regenerate the files with NumPy and PyTorch, run `python export.py /path/to/minrnn-lob` using the original training workspace with the checkpoint, FI-2010 array, segmentation metadata, and validation offsets present.

## Data attribution

Test vectors are causal F3 features quantized from the NoAuction DecPre representation of held-out day 10 from **Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods**, by Adamantios Ntakaris, Martin Magris, Juho Kanniainen, Moncef Gabbouj, and Alexandros Iosifidis. The source data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [Fairdata dataset record](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649) and [paper](https://doi.org/10.1002/for.2543).
