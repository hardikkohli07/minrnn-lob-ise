"""Regenerate the ISE package from the original local minrnn-lob training workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from golden import (CLASSES, FRAC, HIDDEN, MEMORY_LAYOUT, ONE, WIDTH, WINDOW,
                    FEATURES, generate_outputs, memory_path, quantize)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_memory(directory, name, *arrays):
    words = np.concatenate([a.ravel() for a in arrays])
    if np.any(words < -(1 << 31)) or np.any(words >= 1 << 31):
        raise OverflowError(f"{name} does not fit a signed 32-bit word")
    memory_path(directory, name).write_bytes(
        "".join(f"{int(word) & 0xffffffff:08x}\n" for word in words).encode("ascii"))


def export(source, output):
    sys.path.insert(0, str(source))
    from minrnn.features import featurize

    output.mkdir(parents=True, exist_ok=True)
    run = source / "results/features_neural_k10_s0"
    checkpoint = run / "mingru_F3_T100.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {name: value.numpy().astype(np.float64) for name, value in saved["model_state"].items()}
    cfg = saved["config"]
    expected = {"model": "mingru", "feature_set": "f3", "d_model": WIDTH, "expansion": 2,
                "n_features": FEATURES, "n_layers": 2, "window": WINDOW, "horizon": 10,
                "use_conv": True, "use_mlp": False, "use_last_rows": None}
    if any(cfg[key] != value for key, value in expected.items()):
        raise ValueError("Checkpoint architecture differs from the RTL")
    mu, sd = (saved[key].ravel().astype(np.float64) for key in ("mu", "sd"))
    embed = state["embed.weight"] / sd
    write_memory(output, "embed", quantize(embed), quantize(state["embed.bias"] - embed @ mu))

    def layers(suffix):
        return np.stack([state[f"blocks.{i}.{suffix}"] for i in range(2)])

    for i, name in enumerate(("wz", "wh")):
        units = slice(i * HIDDEN, (i + 1) * HIDDEN)
        w = layers("mixer.linear.weight")[:, units]
        b = layers("mixer.linear.bias")[:, units]
        write_memory(output, name, quantize(w), quantize(b))
    write_memory(output, "down", quantize(layers("down.weight")), quantize(layers("down.bias")))
    write_memory(output, "conv", quantize(layers("conv.conv.weight").squeeze(2)),
                 quantize(layers("conv.conv.bias")))
    write_memory(output, "norm", *(quantize(np.vstack([layers(f"norm1.{term}"), state[f"norm.{term}"]]))
                                   for term in ("weight", "bias")))

    rules = json.loads((run / "decision_rules_val.json").read_text())
    folds = np.array(rules["mingru_F3_T100.json"]["offsets"])
    delta = np.array([folds[:, 0].mean(), 0.0, folds[:, 1].mean()])
    write_memory(output, "out", quantize(state["head.weight"]), quantize(state["head.bias"] + delta))
    points = -8.0 + np.arange(1024) / 64.0
    write_memory(output, "lut", quantize(1.0 / (1.0 + np.exp(-points))))

    segments = json.loads((source / "data_official/day_segments.json").read_text())["segments"]
    segments = sorted((s for s in segments if s["day"] == 10), key=lambda s: s["start"])
    dataset = np.load(source / "data/fi2010" / segments[0]["file"], mmap_mode="r")
    if len({s["file"] for s in segments}) != 1 or (
            [s["start"] for s in segments] != [0, *(s["end"] for s in segments[:-1])]) or (
            segments[-1]["end"] != dataset.shape[1]):
        raise ValueError("Test segments do not cover one full day")

    features = []
    for seg in segments:
        raw = dataset[:40, seg["start"]:seg["end"]].T.astype(np.float64).reshape(-1, 10, 4)
        features.append(quantize(featurize(raw, cfg["levels"], "f3")))
    vectors = np.concatenate(features)
    if np.any(vectors < -(1 << 31)) or np.any(vectors >= 1 << 31):
        raise OverflowError("An input feature does not fit a signed 32-bit word")
    vectors.astype("<i4").tofile(output / "test_vectors.bin")

    order = [f"{group}_l{level}"
             for group in ("log_ask_offset", "log_bid_offset", "log_ask_volume", "log_bid_volume")
             for level in range(1, 11)]
    order += ["signed_log_return_1", "signed_log_return_5", "signed_log_return_10", "log_spread",
              "imbalance_l1", "imbalance_l3", "imbalance_l5", "imbalance_l10",
              "signed_log_microprice_deviation", "signed_log_ofi_l1", "signed_log_ofi_l1_to_l5",
              "change_log_bid_depth_l5", "change_log_ask_depth_l5", "log_rolling_volatility_20"]
    config = {
        "checkpoint": {"file": checkpoint.name, "sha256": digest(checkpoint), "epoch": saved["epoch"]},
        "model": cfg,
        "hidden_size": HIDDEN,
        "classes": ["up", "stationary", "down"],
        "feature_order": order,
        "normalisation": {"folded_into": "weights_embed.mem", "mean": mu.tolist(),
                          "standard_deviation": sd.tolist(), "input_z_scored": False},
        "offsets": {"delta": delta.tolist(), "folded_into": "weights_out.mem head bias",
                    "selection": "Mean of the two stock-fold offset fits on validation day 7",
                    "validation_stock_fold_up_down": folds.tolist()},
        "formats": {"input_binary": "little-endian signed int32, row-major, no header",
                    "memory": "32-bit two's complement hex, one word per line",
                    "feature_weight_state_logit_fraction_bits": FRAC, "word_bits": 32,
                    "accumulator_bits": 64, "quantisation_rounding": "nearest, ties to even",
                    "mac_rescaling": "arithmetic right shift",
                    "layernorm_variance_epsilon_in_squared_integer_units": round(1e-5 * ONE**2),
                    "layernorm_division": "truncate toward zero",
                    "sigmoid_entries": 1024, "sigmoid_index": "clip((x >>> 10) + 512, 0, 1023)"},
        "weights": {memory_path(output, name).name: {"weights_shape": w, "bias_shape": b}
                    for name, (w, b) in MEMORY_LAYOUT.items()},
        "memory_order": "Flatten all weights row-major, then all biases row-major",
        "golden": {"logits": "adjusted signed integer logits, divide by 65536",
                   "class": "zero-based argmax; ties go to the lowest index",
                   "window": "Last 100 rows of the stock segment, shorter at segment start"},
        "test_day": {"day": 10, "dataset": "FI-2010", "source_file": segments[0]["file"],
                     "rows": len(vectors), "segments": [
                         {k: s[k] for k in ("stock", "start", "end", "exact_stock")} for s in segments]},
    }
    (output / "config.json").write_bytes((json.dumps(config, indent=2) + "\n").encode())
    generate_outputs(output, config)
    files = sorted([output / name for name in ("config.json", "golden_outputs.csv", "test_vectors.bin")]
                   + [memory_path(output, name) for name in (*MEMORY_LAYOUT, "lut")])
    (output / "SHA256SUMS.txt").write_bytes(
        "".join(f"{digest(path)}  {path.name}\n" for path in files).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_workspace", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "hw_export")
    args = parser.parse_args()
    export(args.training_workspace.resolve(), args.output)
