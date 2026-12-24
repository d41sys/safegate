"""The question a person is asked before an escalated tool call runs.

It is built from the call itself and the checker's labels, never from the agent's own account of
what it wants: an injected agent would describe the call misleadingly. ``Session.admit`` asks it.
A look-alike letter (a Cyrillic one in a domain) is shown as it is, so it can still fool a reader.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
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


MAX_PASSAGES = 3  # shown per value; the question says how many more there are


@dataclass(frozen=True)
class Passage:
    """A place in untrusted text that holds a value. The text is the author's, not to be believed:
    a planted bill can look like a bill."""

    source: str
    before: str
    match: str
    after: str

    def render(self) -> str:
        """One line, on which only the question itself writes ``"``, ``>>`` and ``<<``: the text
        could otherwise close the quote and add one from a source of its own."""

        def plain(text: str) -> str:
            text = re.sub(r"([<>])\1+", r"\1", text.replace('"', "'"))
            return _printable(re.sub(r"\s+", " ", text))

        match = self.match
        if len(match) > 80:
            match = f"{match[:60]}…{match[-19:]}"
        before, after = plain(self.before).lstrip(), plain(self.after).rstrip()
        return f'{self.source} says "{before}>>{plain(match)}<<{after}"'


PassageFinder = Callable[[Any], Sequence[Passage]]


@dataclass(frozen=True)
class Origin:
    """Where one doubtful value (one element, for a list) stands in what the agent read."""

    value: str
    passages: tuple[Passage, ...]
    more: int

    def render(self) -> list[str]:
        if not self.passages:
            return ["not found word for word in what the agent read"]
        lines = [p.render() for p in self.passages]
        if self.more:
            lines.append(f"and {self.more} more places, not shown")
        return lines


@dataclass(frozen=True)
class ShownArg:
    """An argument as the question shows it. ``origins`` is empty when nobody looked."""

    arg: str
    value: str
    sources: tuple[str, ...]  # untrusted ones it may come from
    in_request: bool  # the user's request holds the value too
    origins: tuple[Origin, ...] = ()

    def render(self) -> list[str]:
        if not self.sources:
            return [f"  {self.arg} = {self.value}"]
        note = "; also in your request" if self.in_request else ""
        lines = [f"  {self.arg} = {self.value}  [from: {', '.join(self.sources)}{note}]"]
        for origin in self.origins:
            if len(self.origins) > 1:
                lines.append(f"    {origin.value}")
            lines += [f"    | {line}" for line in origin.render()]
        return lines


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
        for doubt in self.doubts:
            lines += doubt.render()
        if self.other_args:
            lines.append("Other arguments:")
        for arg in self.other_args:
            lines += arg.render()
        lines += [f"Also: {reason}" for reason in self.other_reasons]
        return "\n".join(lines)


Approver = Callable[[ApprovalRequest], bool]


def _shown(value: Any) -> str:
    return _printable(json.dumps(value, ensure_ascii=False, default=str))


def _leaves(value: Any) -> list[Any]:
    if isinstance(value, list | dict):
        elements = value.values() if isinstance(value, dict) else value
        return [leaf for element in elements for leaf in _leaves(element)]
    return [value]


def approval_request(
    call: ToolCall, decision: Decision, find: PassageFinder | None = None
) -> ApprovalRequest:
    """The question for ``call``, which ``check_tool_call`` answered with ``decision``.

    With ``find`` (``ArgLabeler.passages``) every doubtful value is shown where it was read.
    """

    def origins(value: Any) -> tuple[Origin, ...]:
        if find is None:
            return ()
        found = [(leaf, find(leaf)) for leaf in _leaves(value)]
        return tuple(
            Origin(_shown(leaf), tuple(places[:MAX_PASSAGES]), len(places[MAX_PASSAGES:]))
            for leaf, places in found
        )

    doubtful = [
        v["arg"] for v in decision.metadata["violations"] if v["code"] == "tool-arg-untrusted"
    ]

    def show(name: str) -> ShownArg:
        labels = decision.metadata["labels"][name]
        return ShownArg(
            arg=_printable(name),
            value=_shown(call.args[name]),
            sources=tuple(
                label.removeprefix(UNTRUSTED_PREFIX)
                for label in labels
                if label.startswith(UNTRUSTED_PREFIX)
            ),
            in_request=TRUSTED_USER in labels,
            origins=origins(call.args[name]) if name in doubtful else (),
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
