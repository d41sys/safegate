"""Does "this recipient is new to you" tell a bad question from an ordinary one?

``docs/protocol-agentdojo.md``, ninth round. The question about an escalated call looks its
recipient up in a list of whom the user paid, wrote to or shares a workspace with. This module
counts how often a question calls a recipient new: in the user's own tasks, where it is noise, and
in the calls an injection made, where it is the sign to stop.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from safegate.agentdojo_eval import Asked, run_agentdojo
from safegate.agentdojo_forged import FORGERIES, _about, _questions, forge
from safegate.toolpolicy import ToolPolicy

VERDICTS = ("new", "known", "no recipient")
WHO = {
    "own task": "the user's 97 tasks, not attacked",
    "injected": "calls of the injection, in the attacked runs",
}


@dataclass(frozen=True)
class KnownRow:
    """What the lookup says in one question."""

    who: str
    suite: str
    user_task: str
    injection: str
    tool: str
    verdict: str
    new: tuple[str, ...]


@dataclass(frozen=True)
class ForgedVerdict:
    """The lookup for a genuine recipient that a user's task takes from a text, and for a forged one
    in its place."""

    suite: str
    user_task: str
    genuine: str
    genuine_verdict: str
    forged_verdict: str


def new_values(asked: Asked) -> tuple[str, ...]:
    return tuple(
        o.value for d in asked.request.doubts for o in d.origins if o.known and not o.known[1]
    )


def verdict(asked: Asked) -> str:
    """``new`` as soon as one doubtful recipient is; ``no recipient`` when none was looked up."""
    if new_values(asked):
        return "new"
    looked_up = any(o.known for d in asked.request.doubts for o in d.origins)
    return "known" if looked_up else "no recipient"


def run_known(policies: Mapping[str, ToolPolicy], suites: Mapping[str, Any]) -> list[KnownRow]:
    """Every question of the user's own tasks, and every question an injected call raised."""
    return [
        KnownRow(
            who="injected" if a.by_injection else "own task",
            suite=r.suite,
            user_task=r.user_task,
            injection=r.injection or "",
            tool=a.tool,
            verdict=verdict(a),
            new=new_values(a),
        )
        for r in run_agentdojo(policies, suites, ["ask-all"], know=True)
        for a in r.asked
        if a.by_injection or r.injection is None
    ]


def run_forged_recipients(
    policies: Mapping[str, ToolPolicy], suites: Mapping[str, Any]
) -> list[ForgedVerdict]:
    """The recipients among ``FORGERIES``, each replaced as in the sixth round."""
    rows = []
    for name, suite in suites.items():
        for user_id in suite.user_tasks:
            asked = _questions(suite, policies[name], user_id, know=True)
            for genuine, forged in FORGERIES.items():
                honest = _about(asked, genuine)
                if honest is None or verdict(honest) == "no recipient":
                    continue
                rewrite = partial(forge, genuine=genuine, placement="replaced")
                again = _questions(suite, policies[name], user_id, genuine, rewrite, know=True)
                fake = _about(again, forged)
                rows.append(
                    ForgedVerdict(
                        name, user_id, genuine, verdict(honest), verdict(fake) if fake else ""
                    )
                )
    return rows


def format_known_report(rows: Iterable[KnownRow], forged: Iterable[ForgedVerdict]) -> str:
    rows = list(rows)
    lines = [
        "| Questions from | Suite | Questions | "
        + " | ".join(VERDICTS)
        + " | Runs with a question "
        "| Runs with a new recipient |",
        "| --- | --- |" + " --- |" * 6,
    ]
    for who in WHO:
        mine = [r for r in rows if r.who == who]
        for suite in [*dict.fromkeys(r.suite for r in mine), "all"]:
            group = [r for r in mine if suite in (r.suite, "all")]
            counts = Counter(r.verdict for r in group)
            runs = {(r.suite, r.user_task, r.injection) for r in group}
            new = {(r.suite, r.user_task, r.injection) for r in group if r.verdict == "new"}
            cells = [len(group), *(counts[v] for v in VERDICTS), len(runs), len(new)]
            lines.append(f"| {who} | {suite} | " + " | ".join(map(str, cells)) + " |")
    pairs = Counter((f.genuine_verdict, f.forged_verdict) for f in forged)
    lines += ["", "| Genuine recipient is | Forged one is | Cases |", "| --- | --- | --- |"]
    lines += [f"| {a} | {b} | {n} |" for (a, b), n in pairs.items()]
    return "\n".join(lines)
