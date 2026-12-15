"""Re-execute the published small positive control with target-equivalence diagnostics."""

import argparse
import json
import resource
import runpy
import time
from pathlib import Path

import numpy as np
import torch

from .features import digest

PIN = "f1ead23b0d90c5da8d5941b1382eb5baf0aac408"
SHA = "d88117b2cdf18783c4525cb90b246f1109e88f61e93380131f81d216ce957a39"


def check(source, archive):
    if digest(source) != SHA:
        raise ValueError("different source")
    start = time.process_time()
    d = runpy.run_path(str(source))
    train, dev = d["build_dataset"]()
    seen = np.array(
        [any(np.allclose(x["p_star"], y["p_star"], atol=1e-12, rtol=0) for y in train) for x in dev]
    )
    raw = []
    fn = d["run_check_07_tiny_transformer"]
    original = d["eval_model_on_worlds"]

    @torch.no_grad()
    def capture(model, worlds):
        result = original(model, worlds)
        prompt = torch.tensor([x["prompt"] for x in worlds])
        lp = model.all_16_hyp_logprobs(prompt).double().numpy()
        assert np.max(abs(np.exp(lp).sum(1) - 1)) < 2e-6
        tv = np.abs(np.exp(lp) - np.stack([v["p_star"] for v in worlds])).sum(1) * 0.5
        raw.append(
            dict(logq=lp.tolist(), seen_tv=float(tv[seen].mean()), new_tv=float(tv[~seen].mean()))
        )
        assert abs(float(tv.mean()) - result["mean_tv"]) < 1e-5
        return result

    fn.__globals__["eval_model_on_worlds"] = capture
    now = fn()
    was = json.loads(archive.read_text())["checks"]["R9_CHECK_07"]
    errors = {}
    for k, row in now["comparators"].items():
        errors[k] = {m: round(row[m] - was["comparators"][k][m], 9) for m in row}
    return dict(
        pin=PIN,
        sha=SHA,
        archive_sha256=digest(archive),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        cpu_s=time.process_time() - start,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        observed=now,
        delta=errors,
        equivalent_targets=seen.tolist(),
        by_method=dict(zip(list(now["comparators"])[: len(raw)], raw, strict=True)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    a = parser.parse_args()
    print(json.dumps(check(a.source, a.archive), indent=2))
