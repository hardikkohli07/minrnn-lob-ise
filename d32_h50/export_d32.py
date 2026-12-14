"""Regenerate the d32 (H50) ISE package from the minrnn-lob training workspace (branch r16-architecture).

    python d32_h50/export_d32.py /path/to/minrnn-lob          # writes d32_h50/hw_export/

Model: R16 config `d32` = minGRU-F3 with d_model 32, hidden 64 (expansion 2), 2 residual blocks, causal depthwise Conv4,
no MLP, last-row LayerNorm + linear head; 14,979 parameters; strict-forward H50 labels; best-validation-NLL weights.
Same parameter names and fixed-point formats as the d64 package at the repository root.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from golden import (CLASSES, FRAC, HIDDEN, MEMORY_LAYOUT, ONE, WIDTH, WINDOW,  # noqa: E402
                    FEATURES, generate_outputs, memory_path, quantize)

GRID = np.round(np.arange(-1.0, 3.0001, 0.05), 3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_memory(directory, name, *arrays):
    words = np.concatenate([a.ravel() for a in arrays])
    if np.any(words < -(1 << 31)) or np.any(words >= 1 << 31):
        raise OverflowError(f"{name} does not fit a signed 32-bit word")
    memory_path(directory, name).write_bytes(
        "".join(f"{int(word) & 0xffffffff:08x}\n" for word in words).encode("ascii"))


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def macro_f1(y, p):
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def fold_offsets(source, horizon):
    """Cross-fitted (up, down) offsets on validation day 7, exactly as in r16/aggregate.py: fitted on stocks {0,1,2}
    and on {3,4}; the deployed offset is the mean of the two fold fits (as for the d64 package)."""
    sys.path.insert(0, str(source))
    from minrnn.protocols import load_day_segments, load_fi2010_protocol
    z = np.load(source / "results/r16/checkpoints/R16_d32_s0_val_logits.npz")
    y, s = z["labels"], log_softmax(z["logits"].astype(np.float64))
    segs = load_day_segments(source / "data_official/day_segments.json")
    _, val, _, info = load_fi2010_protocol(source / "data/fi2010", horizon, WINDOW, "days6_7_8-10",
                                           purge="conservative", day_segments=segs, label_alignment="forward")
    assert np.array_equal(val.labels[val.index].numpy(), y), "validation labels differ from the saved logits"
    ends = val.index.numpy() + WINDOW - 1
    stock = np.full(len(ends), -1)
    for g in info["segments"]["val"]:
        m = (ends >= g["offset"]) & (ends < g["offset"] + g["n_rows"])
        stock[m] = int(g["source"].split("stock ")[1])
    folds = []
    for fit in (np.isin(stock, [0, 1, 2]), np.isin(stock, [3, 4])):
        best = (-1.0, 0.0, 0.0)
        for bu in GRID:
            for bd in GRID:
                f = macro_f1(y[fit], np.argmax(np.stack([s[fit, 0] + bu, s[fit, 1], s[fit, 2] + bd], 1), 1))
                if f > best[0]:
                    best = (f, float(bu), float(bd))
        folds.append([best[1], best[2]])
    return np.array(folds)


def export(source, output):
    sys.path.insert(0, str(source))
    from minrnn.features import featurize

    output.mkdir(parents=True, exist_ok=True)
    checkpoint = source / "results/r16/checkpoints/R16_d32_s0.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {name: value.numpy().astype(np.float64) for name, value in saved["model_state"].items()}
    cfg = saved["config"]["r16_config"]
    expected = {"d_model": WIDTH, "expansion": HIDDEN // WIDTH, "n_blocks": 2, "mixer": "mingru", "embed": "linear",
                "conv": "depthwise", "conv_k": 4, "conv_dilation": 1, "norm": "layernorm", "norm_pos": "pre",
                "residual": "plain", "mlp_expansion": 0, "readout": "last", "head": "linear",
                "parallel_branch": None, "local_attention": 0, "n_features": FEATURES}
    bad = {k: cfg.get(k) for k, v in expected.items() if cfg.get(k) != v}
    if bad:
        raise ValueError(f"Checkpoint architecture differs from the RTL: {bad}")
    horizon = saved["config"]["horizon"]
    mu, sd = (saved[key].ravel().astype(np.float64) for key in ("mu", "sd"))
    embed = state["embed.weight"] / sd
    write_memory(output, "embed", quantize(embed), quantize(state["embed.bias"] - embed @ mu))

    def layers(suffix):
        return np.stack([state[f"blocks.{i}.{suffix}"] for i in range(2)])

    for i, name in enumerate(("wz", "wh")):
        units = slice(i * HIDDEN, (i + 1) * HIDDEN)
        write_memory(output, name, quantize(layers("mixer.linear.weight")[:, units]),
                     quantize(layers("mixer.linear.bias")[:, units]))
    write_memory(output, "down", quantize(layers("down.weight")), quantize(layers("down.bias")))
    write_memory(output, "conv", quantize(layers("conv.conv.weight").squeeze(2)), quantize(layers("conv.conv.bias")))
    write_memory(output, "norm", *(quantize(np.vstack([layers(f"norm1.{term}"), state[f"norm.{term}"]]))
                                   for term in ("weight", "bias")))

    folds = fold_offsets(source, horizon)
    delta = np.array([folds[:, 0].mean(), 0.0, folds[:, 1].mean()])
    write_memory(output, "out", quantize(state["head.weight"]), quantize(state["head.bias"] + delta))
    points = -8.0 + np.arange(1024) / 64.0
    write_memory(output, "lut", quantize(1.0 / (1.0 + np.exp(-points))))

    segments = json.loads((source / "data_official/day_segments.json").read_text())["segments"]
    segments = sorted((s for s in segments if s["day"] == 10), key=lambda s: s["start"])
    dataset = np.load(source / "data/fi2010" / segments[0]["file"], mmap_mode="r")
    features = []
    for seg in segments:
        raw = dataset[:40, seg["start"]:seg["end"]].T.astype(np.float64).reshape(-1, 10, 4)
        features.append(quantize(featurize(raw, 10, "f3")))
    vectors = np.concatenate(features)
    vectors.astype("<i4").tofile(output / "test_vectors.bin")

    root_config = json.loads((HERE.parent / "hw_export/config.json").read_text())
    config = {
        "checkpoint": {"file": checkpoint.name, "sha256": digest(checkpoint), "epoch": saved["epoch"],
                       "source": "minrnn-lob, branch r16-architecture, results/r16/checkpoints/"},
        "model": {**cfg, "horizon": horizon, "window": WINDOW, "labels": "strict-forward",
                  "parameters": int(sum(v.size for v in state.values()))},
        "hidden_size": HIDDEN,
        "classes": ["up", "stationary", "down"],
        "feature_order": root_config["feature_order"],
        "normalisation": {"folded_into": "weights_embed.mem", "mean": mu.tolist(),
                          "standard_deviation": sd.tolist(), "input_z_scored": False},
        "offsets": {"delta": delta.tolist(), "folded_into": "weights_out.mem head bias",
                    "selection": "Mean of the two stock-fold offset fits on validation day 7",
                    "validation_stock_fold_up_down": folds.tolist()},
        "formats": {**root_config["formats"], "layernorm_mean_and_variance_shift": 5},
        "weights": {memory_path(output, name).name: {"weights_shape": w, "bias_shape": b}
                    for name, (w, b) in MEMORY_LAYOUT.items()},
        "memory_order": "Flatten all weights row-major, then all biases row-major",
        "golden": root_config["golden"],
        "test_day": {"day": 10, "dataset": "FI-2010", "source_file": segments[0]["file"], "rows": len(vectors),
                     "segments": [{k: s[k] for k in ("stock", "start", "end", "exact_stock")} for s in segments]},
    }
    (output / "config.json").write_bytes((json.dumps(config, indent=2) + "\n").encode())
    generate_outputs(output, config)
    files = sorted([output / name for name in ("config.json", "golden_outputs.csv", "test_vectors.bin")]
                   + [memory_path(output, name) for name in (*MEMORY_LAYOUT, "lut")])
    (output / "SHA256SUMS.txt").write_bytes("".join(f"{digest(p)}  {p.name}\n" for p in files).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_workspace", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "hw_export")
    args = parser.parse_args()
    export(args.training_workspace.resolve(), args.output)
