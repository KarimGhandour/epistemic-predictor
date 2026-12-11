"""Post-freeze check for response-length access and vote quantization."""

import sys
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007e import predict, ratings
from experiments.ear002.analyze_ea007d import Inference
from experiments.ear002.run_ea007e import CONFIG, ROOT, config, save_npz


def check(path):
    cfg = config(CONFIG)
    x, y, hard, _ = ratings(path, cfg["ratings"])
    data = []
    with np.load(ROOT / "prospective/measurement/raw.npz") as raw:
        for i in range(32):
            ix = np.r_[raw[f"order{i}"], raw["eval"]]
            rows = []
            for matrix in (x, np.where(np.isnan(x), np.nan, x >= 0.5)):
                p, _ = predict(matrix[ix], np.zeros(len(ix)), y[ix[:36]], 150)
                rows.extend(p[[2, 4]])
            np.testing.assert_array_equal(rows[1], raw[f"p{i}_36"][4])
            data.append(rows)
    loss = (np.array(data) - y[hard]) ** 2
    save_npz(ROOT / "access.npz", predictions=np.array(data))
    inf = Inference(cfg)
    results = {
        key: inf.contrast(loss[:, j + 1], loss[:, j], "orders x hard items")
        for key, j in [("continuous", 0), ("binary", 2)]
    }
    atomic_write_json(ROOT / "access.json", results)
    for key, v in results.items():
        print(key, v["left_mean"], v["right_mean"], v["ci"])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
