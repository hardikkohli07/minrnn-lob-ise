"""Integer reference for the fixed minGRU-F3 d32 (H50) export. Requires NumPy.
Identical to ../golden.py except WIDTH = 32, HIDDEN = 64 and the LayerNorm shift (log2 WIDTH = 5)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FRAC = 16
ONE = 1 << FRAC
FEATURES, WIDTH, HIDDEN, CLASSES, WINDOW = 54, 32, 64, 3, 100
LOG2_WIDTH = 5   # LayerNorm mean/variance divide by WIDTH = 32 with an arithmetic shift
EPS = round(1e-5 * ONE**2)
MEMORY_LAYOUT = {
    "embed": ((WIDTH, FEATURES), (WIDTH,)),
    "wz": ((2, HIDDEN, WIDTH), (2, HIDDEN)),
    "wh": ((2, HIDDEN, WIDTH), (2, HIDDEN)),
    "down": ((2, WIDTH, HIDDEN), (2, WIDTH)),
    "conv": ((2, WIDTH, 4), (2, WIDTH)),
    "norm": ((3, WIDTH), (3, WIDTH)),
    "out": ((CLASSES, WIDTH), (CLASSES,)),
}

def quantize(x):
    return np.rint(np.asarray(x, dtype=np.float64) * ONE).astype(np.int64)


def memory_path(directory, name):
    return directory / ("sigmoid_lut.mem" if name == "lut" else f"weights_{name}.mem")


def read_memory(directory, name):
    words = np.array([int(line, 16) for line in memory_path(directory, name).read_text().splitlines()],
                     dtype=np.uint32).view(np.int32).astype(np.int64)
    if name == "lut":
        if len(words) != 1024:
            raise ValueError("Expected 1,024 LUT entries")
        return words
    weight_shape, bias_shape = MEMORY_LAYOUT[name]
    count = int(np.prod(weight_shape))
    return words[:count].reshape(weight_shape), words[count:].reshape(bias_shape)


def affine(x, weight, bias):
    # Prove every integer product and partial sum is exactly representable in binary64.
    # BLAS then accelerates the same dot products as the Verilog integer MAC.
    bound = int(np.abs(x).max()) * int(np.abs(weight).sum(axis=-1).max())
    if bound >= 1 << 53:
        raise OverflowError("Dot product exceeds the exact binary64 integer range")
    dot = (x.astype(np.float64) @ weight.T.astype(np.float64)).astype(np.int64)
    return (dot >> FRAC) + bias


def norm(x, weight, bias):
    centered = x - (x.sum(axis=-1, keepdims=True) >> LOG2_WIDTH)
    square_mean = (np.square(centered).sum(axis=-1, keepdims=True) >> LOG2_WIDTH) + EPS
    root = np.sqrt(square_mean).astype(np.int64)
    root += (root + 1)**2 <= square_mean
    root -= root**2 > square_mean
    magnitude = (np.abs(centered) << FRAC) // root
    return ((np.sign(centered) * magnitude * weight) >> FRAC) + bias


def sigmoid(x, lut):
    return lut[np.clip((x >> 10) + 512, 0, 1023)]


class Model:
    def __init__(self, directory):
        self.params = {name: read_memory(directory, name) for name in MEMORY_LAYOUT}
        self.lut = read_memory(directory, "lut")

    def predict(self, x):
        """Predict a batch of equal-length independent windows."""
        x = affine(x, *self.params["embed"])
        for layer in range(2):
            layer_parameters = {n: (w[layer], b[layer]) for n, (w, b) in self.params.items()
                                if n in ("norm", "conv", "wz", "wh", "down")}
            a = norm(x, *layer_parameters["norm"])
            kernel, bias = layer_parameters["conv"]
            padded = np.pad(a, ((0, 0), (3, 0), (0, 0)))
            conv = sum(padded[:, i:i + a.shape[1]] * kernel[:, i] for i in range(4))
            conv = (conv >> FRAC) + bias
            z = sigmoid(affine(conv, *layer_parameters["wz"]), self.lut)
            u = affine(conv, *layer_parameters["wh"])
            candidate = np.where(u >= 0, u + ONE // 2, sigmoid(u, self.lut))
            state = np.zeros_like(z[:, 0])
            hidden = np.empty_like(z)
            for t in range(z.shape[1]):
                state = ((ONE - z[:, t]) * state + z[:, t] * candidate[:, t]) >> FRAC
                hidden[:, t] = state
            x = x + affine(hidden, *layer_parameters["down"])
        weight, bias = self.params["norm"]
        return affine(norm(x[:, -1], weight[2], bias[2]), *self.params["out"])


def generate_outputs(directory, config, batch_size=96):
    inputs = np.fromfile(directory / "test_vectors.bin", dtype="<i4").reshape(-1, FEATURES)
    model = Model(directory)
    if len(inputs) != config["test_day"]["rows"]:
        raise ValueError("Unexpected number of input rows")
    with (directory / "golden_outputs.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["row", "stock", "window_rows", "logit_up", "logit_stationary",
                         "logit_down", "class"])
        for seg in config["test_day"]["segments"]:
            start, stop = seg["start"], seg["end"]
            stock = seg["stock"]
            print(f"Scoring stock {stock}, rows {start} through {stop - 1}", flush=True)
            for end in range(start, min(stop, start + WINDOW - 1)):
                logits = model.predict(inputs[None, start:end + 1])[0]
                writer.writerow([end, stock, end - start + 1, *logits, int(logits.argmax())])
            for lo in range(start + WINDOW - 1, stop, batch_size):
                ends = np.arange(lo, min(stop, lo + batch_size))
                logits = model.predict(inputs[ends[:, None] + np.arange(1 - WINDOW, 1)])
                writer.writerows([end, stock, WINDOW, *row, cls]
                                 for end, row, cls in zip(ends, logits, logits.argmax(axis=1)))


def verify(directory, config):
    files = {"config.json", "test_vectors.bin", "golden_outputs.csv", "sigmoid_lut.mem"}
    files.update(memory_path(directory, name).name for name in MEMORY_LAYOUT)
    seen = set()
    for line in (directory / "SHA256SUMS.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name not in files or name in seen:
            raise ValueError(f"Unexpected checksum entry: {name}")
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        seen.add(name)
    if seen != files:
        raise ValueError(f"Missing checksum entries: {sorted(files - seen)}")
    vectors = np.fromfile(directory / "test_vectors.bin", dtype="<i4").reshape(-1, FEATURES)
    model = Model(directory)
    count = 0
    with (directory / "golden_outputs.csv").open(newline="") as source:
        rows = csv.DictReader(source)
        for segment in config["test_day"]["segments"]:
            start, stop = segment["start"], segment["end"]
            for row in range(start, stop):
                item = next(rows)
                length = min(row - start + 1, WINDOW)
                if (int(item["row"]), int(item["stock"]), int(item["window_rows"])) != (
                        row, segment["stock"], length):
                    raise ValueError(f"Invalid CSV metadata at row {row}")
                if row in (start, start + WINDOW - 1, stop - 1):
                    x = vectors[None, row - length + 1:row + 1]
                    logits = model.predict(x)[0].tolist()
                    actual = [int(item[k]) for k in ("logit_up", "logit_stationary", "logit_down")]
                    if actual != logits or int(item["class"]) != int(np.argmax(logits)):
                        raise ValueError(f"Golden mismatch at row {row}")
                    count += 1
        if next(rows, None) is not None or stop != len(vectors):
            raise ValueError("Unequal vector and output lengths")
    print(f"Verified {len(seen)} checksums, all {len(vectors)} row records, and {count} inference cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("hw_export"))
    args = parser.parse_args()
    verify(args.directory, json.loads((args.directory / "config.json").read_text()))
