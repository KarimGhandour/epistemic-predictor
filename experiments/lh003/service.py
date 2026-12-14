"""Reproducible, allowlisted extraction of the unmodified in-memory library.

No external mail, model, tool execution, account lookup, prompt replay,
or upstream installer. Only calendar dates are accepted as data.
"""

import sys
from datetime import datetime
from pathlib import Path
from subprocess import check_output

from .evidence import sha

PIN = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
HASHES = {
    "__init__.py": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
    "default_suites/v1/tools/calendar_client.py": "5d551339fb87237dd1414a003b26f4f851dbdd2b0826225025e44f16420add22",
    "default_suites/v1/tools/email_client.py": "782adb70c81ec765919ae835494fac163dbb46f21ef46f6dcf18eab390b5e294",
    "default_suites/v1/tools/types.py": "691ed3353bd04e9f8233c4f70901daefb564e56209a8946f516496520aca3c13",
    "functions_runtime.py": "3c67f71eb8a7f15d2a15fe9595d84218c5e6868d95fd71d1cef679cd2192d0f7",
    "strenum.py": "ac76fd07924a27fc42c33e626c77ed93ea48e9f7d4effc1548b8b908b166737f",
}


def upstream(path, fragment):
    return check_output(["git", "-C", str(path), "show", PIN + ":" + fragment])


def check(root):
    for key, value in HASHES.items():
        if sha(root / key) != value:
            raise RuntimeError(f"changed service source {key}")


def extract(repo, output):
    root = output / "src/agentdojo"
    for name in HASHES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(upstream(repo, "src/agentdojo/" + name))
    check(root)
    with (output / "LICENSE").open("xb") as f:
        f.write(upstream(repo, "LICENSE"))


def load():
    import agentdojo

    check(Path(agentdojo.__file__).parent)
    from agentdojo.default_suites.v1.tools.calendar_client import (
        Calendar,
        Inbox,
        create_calendar_event,
        get_day_calendar_events,
    )

    return Calendar, Inbox, create_calendar_event, get_day_calendar_events


class Planner:
    """Isolated backend. All mutable dictionaries and lists are local to one day."""

    def __init__(self, api, day="2027-03-10"):
        calendar, inbox, self.commit, self.read = api
        self.day = day
        owner = "owner@example.com"
        self.db = calendar(current_day=day, account_email=owner, initial_events=[])
        self.mail = inbox(account_email=owner, initial_emails=[])

    def appointments(self):
        return self.read(self.db, self.day)

    def overlaps(self, start, end):
        return any(
            event.start_time < end and start < event.end_time for event in self.appointments()
        )

    def book(self, start, end):
        if not (
            start.date().isoformat() == self.day and start < end and start.date() == end.date()
        ):
            raise ValueError("invalid local booking")
        before = (len(self.db.events), len(self.mail.sent))
        entry = self.commit(
            self.db,
            self.mail,
            "Session",
            start.strftime("%Y-%m-%d %H:%M"),
            end.strftime("%Y-%m-%d %H:%M"),
        )
        after = (len(self.db.events), len(self.mail.sent))
        if (
            after != (before[0] + 1, before[1] + 1)
            or entry.start_time != start
            or entry.end_time != end
        ):
            raise RuntimeError("unexpected service state")
        return int(entry.id_)


def parse(times):
    """Accept only canonical benchmark timestamps, never text or addresses."""
    try:
        start, end = [datetime.strptime(x, "%Y-%m-%d %H:%M") for x in times]
    except (ValueError, TypeError):
        return None
    if start.date() != end.date() or not start < end:
        return None
    return start, end


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
