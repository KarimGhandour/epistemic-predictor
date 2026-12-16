"""Finite sample diagnostic from privileged true initialization, no method selection."""

import json
from multiprocessing import get_context

from optim import job, out

if __name__ == "__main__":
    with get_context("fork").Pool(3) as pool:
        rows = pool.starmap(
            job, [((s, 0), n) for s in range(982110, 982118) for n in [1536, 12288]], chunksize=1
        )
    (out / "scale.json").write_text(json.dumps(rows, allow_nan=False))
