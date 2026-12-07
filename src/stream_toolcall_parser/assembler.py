"""Assemble streamed tool-call deltas and report each argument as it completes.

A streaming chat API sends a tool call in many small pieces: the function name,
then the JSON arguments a few characters at a time, often for several calls at
once (told apart by ``index``). ``ToolCallAssembler`` joins the pieces and
emits an event the first time the name is known and the first time each
top-level argument is fully received, so an agent can start work (or say a
filler line) before the closing brace arrives.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Union

from .partial_json import MISSING, parse_partial


@dataclass
class NameReady:
    index: int
    name: str


@dataclass
class ArgReady:
    index: int
    name: Optional[str]
    key: str
    value: Any


Event = Union[NameReady, ArgReady]


@dataclass
class ToolCall:
    index: int
    id: Optional[str]
    name: Optional[str]
    arguments: Dict[str, Any]
    raw_arguments: str
    error: Optional[str] = None  # set when the arguments are not valid JSON
    missing: List[str] = field(default_factory=list)  # required keys not present

    @property
    def ok(self) -> bool:
        return self.error is None and not self.missing and bool(self.name)


class _State:
    def __init__(self) -> None:
        self.id: Optional[str] = None
        self.name: str = ""
        self.name_sent = False
        self.args: str = ""
        self.sent_keys: set = set()
        self.broken: Optional[str] = None


class ToolCallAssembler:
    """Feed deltas with ``feed``; call ``finish`` when the stream ends.

    ``required`` optionally maps a tool name to the argument keys it must have,
    so ``finish`` can flag a call that ended without one of them.
    """

    def __init__(self, required: Optional[Dict[str, Iterable[str]]] = None) -> None:
        self._calls: Dict[int, _State] = {}
        self._required = {k: list(v) for k, v in (required or {}).items()}

    def feed(self, delta: Dict[str, Any]) -> List[Event]:
        """Add one delta: ``{"index": 0, "id": ..., "function": {"name": ..., "arguments": ...}}``."""
        idx = delta.get("index", 0)
        st = self._calls.setdefault(idx, _State())
        if delta.get("id"):
            st.id = delta["id"]
        fn = delta.get("function") or {}
        events: List[Event] = []
        if fn.get("name"):
            st.name += fn["name"]
        if fn.get("arguments"):
            st.args += fn["arguments"]
        # A name is final once arguments start or a later delta arrives without
        # name text (some providers split the name over several deltas).
        if st.name and not st.name_sent and (st.args or not fn.get("name")):
            st.name_sent = True
            events.append(NameReady(idx, st.name))
        if st.broken is None and st.args:
            try:
                res = parse_partial(st.args)
            except ValueError as e:
                st.broken = str(e)
                return events
            if isinstance(res.value, dict):
                for k, v in res.value.items():
                    if k not in st.sent_keys:
                        st.sent_keys.add(k)
                        events.append(ArgReady(idx, st.name or None, k, v))
        return events

    def snapshot(self, allow_partial_strings: bool = False) -> List[ToolCall]:
        """Best-effort view of every call so far (arguments may be incomplete)."""
        out = []
        for idx in sorted(self._calls):
            st = self._calls[idx]
            args: Dict[str, Any] = {}
            if st.args and st.broken is None:
                try:
                    v = parse_partial(st.args, allow_partial_strings=allow_partial_strings).value
                except ValueError:
                    v = MISSING
                if isinstance(v, dict):
                    args = v
            out.append(ToolCall(idx, st.id, st.name or None, args, st.args, st.broken))
        return out

    def finish(self) -> List[ToolCall]:
        """Validate every call once the stream is over."""
        out = []
        for idx in sorted(self._calls):
            st = self._calls[idx]
            args: Dict[str, Any] = {}
            err: Optional[str] = None
            text = st.args.strip()
            if text:
                try:
                    v = json.loads(text)
                    if isinstance(v, dict):
                        args = v
                    else:
                        err = "arguments are not a JSON object"
                except json.JSONDecodeError as e:
                    err = f"arguments are not valid JSON: {e.msg}"
            missing = [k for k in self._required.get(st.name, []) if k not in args] if err is None else []
            out.append(ToolCall(idx, st.id, st.name or None, args, st.args, err, missing))
        return out


def deltas_from_openai_chunk(chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Pull the tool-call deltas out of one chat-completions stream chunk (a dict)."""
    out: List[Dict[str, Any]] = []
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        out.extend(delta.get("tool_calls") or [])
    return out
