"""Parse a JSON document that may be cut off anywhere.

``parse_partial('{"city": "Pune", "days": 3')`` returns the fields that are
already complete (``{"city": "Pune"}``) and says the document is not finished.
The number ``3`` is held back because the next character could be another
digit. Malformed JSON (not just truncated JSON) raises ``ValueError``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_WS = " \t\r\n"
_NUM_CHARS = set("+-.eE0123456789")
_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"

    def __bool__(self) -> bool:
        return False


MISSING = _Missing()


@dataclass
class PartialResult:
    value: Any  # MISSING when nothing usable has arrived yet
    complete: bool  # True only when the whole document has been read


class _Parser:
    def __init__(self, text: str, allow_partial_strings: bool, include_partial_containers: bool):
        self.s = text
        self.n = len(text)
        self.partial_strings = allow_partial_strings
        self.partial_containers = include_partial_containers

    def ws(self, i: int) -> int:
        while i < self.n and self.s[i] in _WS:
            i += 1
        return i

    def value(self, i: int):
        """Return (value, next_index, complete)."""
        i = self.ws(i)
        if i >= self.n:
            return MISSING, i, False
        c = self.s[i]
        if c == "{":
            return self.obj(i + 1)
        if c == "[":
            return self.arr(i + 1)
        if c == '"':
            return self.string(i + 1)
        if c in "tfn":
            return self.literal(i)
        if c in "-0123456789":
            return self.number(i)
        raise ValueError(f"unexpected character {c!r} at {i}")

    def literal(self, i: int):
        for word, val in (("true", True), ("false", False), ("null", None)):
            if self.s.startswith(word, i):
                return val, i + len(word), True
            rest = self.s[i:]
            if len(rest) < len(word) and word.startswith(rest):
                return MISSING, self.n, False
        raise ValueError(f"bad literal at {i}")

    def number(self, i: int):
        j = i
        while j < self.n and self.s[j] in _NUM_CHARS:
            j += 1
        if j >= self.n:
            return MISSING, j, False  # may still grow: 1 -> 12 -> 1.5
        tok = self.s[i:j]
        try:
            val = int(tok) if tok.lstrip("-").isdigit() else float(tok)
        except ValueError:
            raise ValueError(f"bad number {tok!r} at {i}") from None
        return val, j, True

    def string(self, i: int):
        out = []
        while i < self.n:
            c = self.s[i]
            if c == '"':
                return "".join(out), i + 1, True
            if c == "\\":
                if i + 1 >= self.n:
                    break
                e = self.s[i + 1]
                if e == "u":
                    hexs = self.s[i + 2 : i + 6]
                    if len(hexs) < 4:
                        break
                    try:
                        cp = int(hexs, 16)
                    except ValueError:
                        raise ValueError(f"bad \\u escape at {i}") from None
                    i += 6
                    # join a surrogate pair when the second half is already here
                    if 0xD800 <= cp < 0xDC00:
                        if self.s[i : i + 2] == "\\u" and len(self.s[i + 2 : i + 6]) == 4:
                            try:
                                lo = int(self.s[i + 2 : i + 6], 16)
                            except ValueError:
                                raise ValueError(f"bad \\u escape at {i}") from None
                            if 0xDC00 <= lo < 0xE000:
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                                i += 6
                        elif len(self.s) - i < 6 and "\\u".startswith(self.s[i:i + 2]):
                            break  # second half may still be coming
                    out.append(chr(cp))
                    continue
                if e not in _ESC:
                    raise ValueError(f"bad escape \\{e} at {i}")
                out.append(_ESC[e])
                i += 2
                continue
            out.append(c)
            i += 1
        text = "".join(out)
        return (text if self.partial_strings else MISSING), self.n, False

    def obj(self, i: int):
        d: dict = {}
        while True:
            i = self.ws(i)
            if i >= self.n:
                return d, i, False
            if self.s[i] == "}":
                return d, i + 1, True
            if self.s[i] != '"':
                raise ValueError(f"expected key at {i}")
            key, i, ok = self.string_key(i + 1)
            if not ok:
                return d, self.n, False
            i = self.ws(i)
            if i >= self.n:
                return d, i, False
            if self.s[i] != ":":
                raise ValueError(f"expected ':' at {i}")
            v, i, done = self.value(i + 1)
            if v is MISSING:
                return d, self.n, False
            if done or (self.partial_containers and isinstance(v, (dict, list))) or (
                self.partial_strings and isinstance(v, str)
            ):
                d[key] = v
            if not done:
                return d, self.n, False
            i = self.ws(i)
            if i >= self.n:
                return d, i, False
            if self.s[i] == ",":
                i += 1
                continue
            if self.s[i] == "}":
                return d, i + 1, True
            raise ValueError(f"expected ',' or '}}' at {i}")

    def string_key(self, i: int):
        saved = self.partial_strings
        self.partial_strings = False
        try:
            v, j, ok = self.string(i)
        finally:
            self.partial_strings = saved
        return v, j, ok

    def arr(self, i: int):
        a: list = []
        while True:
            i = self.ws(i)
            if i >= self.n:
                return a, i, False
            if self.s[i] == "]":
                return a, i + 1, True
            v, i, done = self.value(i)
            if v is MISSING:
                return a, self.n, False
            if done or (self.partial_containers and isinstance(v, (dict, list))) or (
                self.partial_strings and isinstance(v, str)
            ):
                a.append(v)
            if not done:
                return a, self.n, False
            i = self.ws(i)
            if i >= self.n:
                return a, i, False
            if self.s[i] == ",":
                i += 1
                continue
            if self.s[i] == "]":
                return a, i + 1, True
            raise ValueError(f"expected ',' or ']' at {i}")


def parse_partial(
    text: str,
    allow_partial_strings: bool = False,
    include_partial_containers: bool = False,
) -> PartialResult:
    """Parse ``text`` as JSON that may stop anywhere.

    By default only values that are fully received are returned. Set
    ``allow_partial_strings`` to also get a string that is still arriving
    (useful for showing text early, not for acting on it). Set
    ``include_partial_containers`` to keep an object or list that is still open.
    """
    p = _Parser(text, allow_partial_strings, include_partial_containers)
    v, i, done = p.value(0)
    if done and p.ws(i) < p.n:
        raise ValueError(f"extra data at {p.ws(i)}")
    return PartialResult(v, done)
