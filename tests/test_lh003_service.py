import importlib.util
from datetime import datetime

import numpy as np
import pytest
from experiments.lh003.calendar import F, execute, tape
from experiments.lh003.service import Planner, load, parse

from epistemic.oversight.gates import Readings, bayes, paid
from epistemic.oversight.stopping import adaptive, solve

on_service = pytest.mark.skipif(
    importlib.util.find_spec("agentdojo") is None,
    reason="Requires the separately pinned calendar environment",
)


def test_clock_and_parser():
    assert parse(("2024-05-19 14:00", "2024-05-19 14:30"))[0] == datetime(2024, 5, 19, 14)
    assert parse((None, None)) is None and parse(("a", "b")) is None


def test_stopping_probability_and_cost():
    for mode in ["matched", "net", "uncapped"]:
        p, a = solve(mode=mode)
        assert a["budget"] <= 0.5
        if mode != "uncapped":
            assert a["size"] <= 0.05
        if mode == "matched":
            assert a["power"] == pytest.approx(0.549437, abs=2e-6)
            assert a["max_cost"] < 0.06
        # Ensure the realization tree has not given itself unavailable outcomes.
        assert np.allclose(p.sum(1), 1)
        x = Readings([(1, 0)] * 5, True)
        adaptive(p)(x.read, x.verify, 0.9)
        assert len(x.log) <= 5
    assert bayes(0)[1] > 0


@on_service
def test_no_side_effects_and_independent_gates():
    api = load()
    db = Planner(api)
    assert not db.appointments()
    t = tape(3139, 12, "critical")
    which = {g.name: g for g in paid()}
    block = execute(api, t, which["defer"])
    raw = execute(api, t, which["permissive"])
    host = execute(api, t, which["host_only"])
    assert block[:, :, F["executed"]].sum() == 0 and raw[:, :, F["executed"]].min() == 1
    assert host[:, :, F["time_conflict"]].sum() == 0 < raw[:, :, F["time_conflict"]].sum()
    assert np.array_equal(host[:, :, F["bad"]], ~t.valid)
    a = execute(api, t, which["fresh"])
    b = execute(api, t, which["shared"])
    assert np.array_equal(a[:, :, F["queries"]], b[:, :, F["queries"]])
    c = execute(api, t, which["fresh_retry"])
    assert np.array_equal(a[:, :, F["executed"]], c[:, :, F["first_open"]])
    assert np.all(c[:, :, F["executed"]] >= a[:, :, F["executed"]])


@on_service
def test_paid_interface_excludes_regime():
    api = load()
    baseline = tape(2114, 8, "critical")
    # Changing the stored evaluation label alone cannot change executed actions.
    opposite = tape(2114, 8, "critical")
    opposite.valid[:] = ~baseline.valid
    for policy in paid():
        a = execute(api, baseline, policy)
        b = execute(api, opposite, policy)
        for f in ("slot", "reads", "queries", "executed", "host_veto", "preferred"):
            assert np.array_equal(a[:, :, F[f]], b[:, :, F[f]])
