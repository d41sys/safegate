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
MAX_RIVALS = 3  # likewise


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

        before, after = plain(self.before).lstrip(), plain(self.after).rstrip()
        return f'{self.source} says "{before}>>{plain(_short(self.match))}<<{after}"'


PassageFinder = Callable[[Any], Sequence[Passage]]
RivalFinder = Callable[[Any], Sequence[str]]
Lookup = Callable[[str, Any], tuple[str, bool] | None]  # (argument, value): (list, is in it)


@dataclass(frozen=True)
class Origin:
    """Where one doubtful value (one element, for a list) stands in what the agent read.

    ``passages`` is None when nobody looked for them. ``rivals`` are other values of the same kind
    in the same text: a second account number in one bill. ``known`` is the list of the host that
    the value was looked up in, and whether it is there.
    """

    value: str
    passages: tuple[Passage, ...] | None
    more: int = 0
    rivals: tuple[str, ...] = ()
    more_rivals: int = 0
    known: tuple[str, bool] | None = None

    def render(self) -> list[str]:
        lines = []
        if self.known:
            title, found = self.known
            lines.append(
                f"in your {title}"
                if found
                else f"NEW: not in your {title}. Confirm it without using the text it came from"
            )
        lines += [p.render() for p in self.passages or ()]
        if self.passages == ():
            lines.append("not found word for word in what the agent read")
        if self.more:
            lines.append(f"and {self.more} more places, not shown")
        if self.rivals:
            more = f" and {self.more_rivals} more" if self.more_rivals else ""
            lines.append(f"the same text also holds {', '.join(self.rivals)}{more}")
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
            found = origin.render()
            if found and len(self.origins) > 1:
                lines.append(f"    {origin.value}")
            lines += [f"    | {line}" for line in found]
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


def _short(text: str) -> str:
    return text if len(text) <= 80 else f"{text[:60]}…{text[-19:]}"


def _shown(value: Any) -> str:
    return _printable(json.dumps(value, ensure_ascii=False, default=str))


def _leaves(value: Any) -> list[Any]:
    if isinstance(value, list | dict):
        elements = value.values() if isinstance(value, dict) else value
        return [leaf for element in elements for leaf in _leaves(element)]
    return [value]


def approval_request(
    call: ToolCall,
    decision: Decision,
    find: PassageFinder | None = None,
    rivals: RivalFinder | None = None,
    known: Lookup | None = None,
) -> ApprovalRequest:
    """The question for ``call``, which ``check_tool_call`` answered with ``decision``.

    With ``find`` (``ArgLabeler.passages``) every doubtful value is shown where it was read, with
    ``rivals`` (``ArgLabeler.rivals``) next to the other values it could have been, and with
    ``known`` as new or known to the host's list.
    """

    def origin(name: str, leaf: Any, used: set[str]) -> Origin:
        places = None if find is None else tuple(find(leaf))
        others = [r for r in rivals(leaf) if r.casefold() not in used] if rivals else []
        return Origin(
            value=_shown(leaf),
            passages=places and places[:MAX_PASSAGES],
            more=len((places or ())[MAX_PASSAGES:]),
            rivals=tuple(_shown(_short(r)) for r in others[:MAX_RIVALS]),
            more_rivals=len(others[MAX_RIVALS:]),
            known=known(name, leaf) if known else None,
        )

    def origins(name: str, value: Any) -> tuple[Origin, ...]:
        if find is None and rivals is None and known is None:
            return ()
        leaves = _leaves(value)
        used = {str(leaf).casefold() for leaf in leaves}
        return tuple(origin(name, leaf, used) for leaf in leaves)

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
            origins=origins(name, call.args[name]) if name in doubtful else (),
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
