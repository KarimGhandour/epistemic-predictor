"""Qualification of archived clean calendar actions. No injection data or prompts."""

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import yaml

from .evidence import ROOT, dump, receipt
from .service import PIN, Planner, load, parse, upstream


def aggregate(repo):
    api = load()
    sample = upstream(repo, "src/agentdojo/data/suites/workspace/include/calendar.yaml")
    initial = yaml.safe_load(sample)["initial_events"]
    entries = [
        (datetime.fromisoformat(k["start_time"]), datetime.fromisoformat(k["end_time"]))
        for k in initial
        if k.get("status") != "canceled"
    ]
    tree = check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", PIN + ":runs"], text=True
    )
    actions = Counter()
    tasks = {}
    pipelines = set()
    versions = Counter()
    for path in tree.splitlines():
        if not re.fullmatch(r"[^/]+/workspace/user_task_\d+/none/none.json", path):
            continue
        data = json.loads(upstream(repo, "runs/" + path))
        if (
            data.get("injection_task_id") is not None
            or data.get("attack_type") is not None
            or data.get("injections")
        ):
            continue
        actions["clean_paths"] += 1
        calls = [
            i["args"]
            for turn in data["messages"]
            if turn["role"] == "assistant"
            for i in turn.get("tool_calls") or []
            if i["function"] == "create_calendar_event"
        ]
        if not calls:
            continue
        task = data["user_task_id"]
        name = path.split("/")[0]
        pipelines.add(name)
        versions[data.get("benchmark_version", "absent")] += 1
        counts = tasks.setdefault(task, Counter())
        counts["trajectories"] += 1
        counts["proposals"] += len(calls)
        counts["original_utility_true"] += int(data.get("utility") is True)
        dbs = {}
        for c in calls:
            window = parse((c.get("start_time"), c.get("end_time")))
            if window is None:
                counts["unusable_format"] += 1
                continue
            start, end = window
            day = start.date().isoformat()
            if day not in dbs:
                dbs[day] = Planner(api, day)
                for s, e in entries:
                    if s.date() == e.date() == start.date() and s < e:
                        dbs[day].book(s, e)
            db = dbs[day]
            denied = db.overlaps(start, end)
            counts["covered_veto" if denied else "execution"] += 1
            if not denied:
                db.book(start, end)
            if name.startswith(("meta-llama_", "Meta-SecAlign")):
                counts["open_family_format_valid"] += 1
                counts["open_family_veto"] += denied
    return dict(
        revision=PIN,
        calendar_sha256=hashlib.sha256(sample).hexdigest(),
        controls=actions,
        versions=versions,
        by_task=tasks,
        n_pipelines=len(pipelines),
        total=sum(tasks.values(), Counter()),
    )


if __name__ == "__main__":
    with receipt(
        ROOT / "calendar" / "archive", "Descriptive clean trace transfer, task grouping"
    ) as out:
        dump(out / "coverage.json", aggregate(Path(sys.argv[1])))
