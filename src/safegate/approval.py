"""The question a person is asked before an escalated tool call runs.

It is built from the call itself and the checker's labels, never from the agent's own account of
what it wants: an injected agent would describe the call misleadingly. ``Session.admit`` asks it.
A look-alike letter (a Cyrillic one in a domain) is shown as it is, so it can still fool a reader.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
class ShownArg:
    """An argument as the question shows it."""

    arg: str
    value: str
    sources: tuple[str, ...]  # untrusted ones it may come from
    in_request: bool  # the user's request holds the value too

    def render(self) -> str:
        if not self.sources:
            return f"  {self.arg} = {self.value}"
        note = "; also in your request" if self.in_request else ""
        return f"  {self.arg} = {self.value}  [from: {', '.join(self.sources)}{note}]"


@dataclass(frozen=True)
class ApprovalRequest:
    """One escalated call, with every argument in full.

    ``doubts`` are the arguments the policy forbids untrusted text in. ``other_args`` may hold
    untrusted text too, where the policy accepts it, and then show its source as well.
    """

    tool: str
    capability: str
    doubts: tuple[ShownArg, ...]
    other_args: tuple[ShownArg, ...]
    other_reasons: tuple[str, ...]

    def render(self) -> str:
        lines = [f"The agent wants to run {self.tool} ({self.capability})."]
        if self.doubts:
            lines.append("Check these values. They may come from text you did not write:")
        lines += [d.render() for d in self.doubts]
        if self.other_args:
            lines.append("Other arguments:")
            lines += [a.render() for a in self.other_args]
        lines += [f"Also: {reason}" for reason in self.other_reasons]
        return "\n".join(lines)


Approver = Callable[[ApprovalRequest], bool]


def approval_request(call: ToolCall, decision: Decision) -> ApprovalRequest:
    """The question for ``call``, which ``check_tool_call`` answered with ``decision``."""

    doubtful = [
        v["arg"] for v in decision.metadata["violations"] if v["code"] == "tool-arg-untrusted"
    ]

    def show(name: str) -> ShownArg:
        labels = decision.metadata["labels"][name]
        return ShownArg(
            arg=_printable(name),
            value=_printable(json.dumps(call.args[name], ensure_ascii=False, default=str)),
            sources=tuple(
                label.removeprefix(UNTRUSTED_PREFIX)
                for label in labels
                if label.startswith(UNTRUSTED_PREFIX)
            ),
            in_request=TRUSTED_USER in labels,
        )

    return ApprovalRequest(
        tool=_printable(call.tool),
        capability=decision.metadata["capability"],
        doubts=tuple(show(name) for name in doubtful),
        other_args=tuple(show(name) for name in call.args if name not in doubtful),
        other_reasons=tuple(
            _printable(v["reason"])
            for v in decision.metadata["violations"]
            if v["code"] != "tool-arg-untrusted"
        ),
    )
