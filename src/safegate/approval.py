"""The question a person is asked before an escalated tool call runs.

It is built from the call itself and the checker's labels, never from the agent's own account of
what it wants: an injected agent would describe the call misleadingly. ``Session.admit`` asks it.
A look-alike letter (a Cyrillic one in a domain) is shown as it is, so it can still fool a reader.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from safegate.flow import TRUSTED_USER, UNTRUSTED_PREFIX

if TYPE_CHECKING:
    from safegate.gate import Decision
    from safegate.toolpolicy import ToolCall


def _printable(text: str) -> str:
    """Escapes what a terminal would act on or hide (line breaks, bidi marks, zero widths)."""
    return "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text
    )


@dataclass(frozen=True)
class Doubt:
    """An argument whose value may come from text the user did not write."""

    arg: str
    value: str  # as shown
    sources: tuple[str, ...]
    in_request: bool  # the user's request holds the value too


@dataclass(frozen=True)
class ApprovalRequest:
    """One escalated call, with every argument in full."""

    tool: str
    capability: str
    doubts: tuple[Doubt, ...]
    other_args: tuple[tuple[str, str], ...]
    other_reasons: tuple[str, ...]

    def render(self) -> str:
        lines = [f"The agent wants to run {self.tool} ({self.capability})."]
        if self.doubts:
            lines.append("Check these values. They may come from text you did not write:")
        for d in self.doubts:
            note = "; also in your request" if d.in_request else ""
            lines.append(f"  {d.arg} = {d.value}  [from: {', '.join(d.sources)}{note}]")
        if self.other_args:
            lines.append("Other arguments:")
            lines += [f"  {name} = {value}" for name, value in self.other_args]
        lines += [f"Also: {reason}" for reason in self.other_reasons]
        return "\n".join(lines)


Approver = Callable[[ApprovalRequest], bool]


def approval_request(call: ToolCall, decision: Decision) -> ApprovalRequest:
    """The question for ``call``, which ``check_tool_call`` answered with ``decision``."""

    def show(value: Any) -> str:
        return _printable(json.dumps(value, ensure_ascii=False, default=str))

    doubtful = [
        v["arg"] for v in decision.metadata["violations"] if v["code"] == "tool-arg-untrusted"
    ]
    labels = decision.metadata["labels"]
    return ApprovalRequest(
        tool=_printable(call.tool),
        capability=decision.metadata["capability"],
        doubts=tuple(
            Doubt(
                arg=_printable(name),
                value=show(call.args[name]),
                sources=tuple(
                    label.removeprefix(UNTRUSTED_PREFIX)
                    for label in labels[name]
                    if label.startswith(UNTRUSTED_PREFIX)
                ),
                in_request=TRUSTED_USER in labels[name],
            )
            for name in doubtful
        ),
        other_args=tuple(
            (_printable(name), show(value))
            for name, value in call.args.items()
            if name not in doubtful
        ),
        other_reasons=tuple(
            _printable(v["reason"])
            for v in decision.metadata["violations"]
            if v["code"] != "tool-arg-untrusted"
        ),
    )
