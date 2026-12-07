import json
import random

import pytest

from stream_toolcall_parser import MISSING, parse_partial


def test_complete_document():
    r = parse_partial('{"a": 1, "b": [true, null, "x"]}')
    assert r.complete and r.value == {"a": 1, "b": [True, None, "x"]}


def test_only_finished_fields_are_returned():
    r = parse_partial('{"city": "Pune", "days": 3')
    assert not r.complete
    assert r.value == {"city": "Pune"}  # 3 could still become 30


def test_number_is_released_once_a_delimiter_follows():
    assert parse_partial('{"days": 3,').value == {"days": 3}
    assert parse_partial('{"days": 3.5}').value == {"days": 3.5}
    assert parse_partial('{"days": -2e3 }').value == {"days": -2000.0}


def test_unfinished_string_is_held_back_by_default():
    assert parse_partial('{"q": "hello wor').value == {}
    r = parse_partial('{"q": "hello wor', allow_partial_strings=True)
    assert r.value == {"q": "hello wor"} and not r.complete


def test_key_cut_in_the_middle():
    assert parse_partial('{"na').value == {}
    assert parse_partial('{"name"').value == {}
    assert parse_partial('{"name":').value == {}


def test_nested_partial_container_is_dropped_unless_asked():
    text = '{"a": 1, "b": {"c": 2, "d": [1, 2'
    assert parse_partial(text).value == {"a": 1}
    full = parse_partial(text, include_partial_containers=True).value
    assert full == {"a": 1, "b": {"c": 2, "d": [1]}}


def test_nested_complete_container_is_kept():
    r = parse_partial('{"a": {"b": [1, 2]}, "c": "')
    assert r.value == {"a": {"b": [1, 2]}}


def test_escapes_and_unicode():
    r = parse_partial('{"t": "a\\nb \\"q\\" \\u0939\\u093f"}')
    assert r.value == {"t": 'a\nb "q" \u0939\u093f'}


def test_cut_inside_an_escape_does_not_break():
    assert parse_partial('{"t": "ab\\', allow_partial_strings=True).value == {"t": "ab"}
    assert parse_partial('{"t": "ab\\u09', allow_partial_strings=True).value == {"t": "ab"}


def test_surrogate_pair_is_joined_and_half_pair_is_waited_for():
    assert parse_partial('{"t": "\\ud83d\\ude00"}').value == {"t": "\U0001F600"}
    half = parse_partial('{"t": "x\\ud83d', allow_partial_strings=True)
    assert half.value == {"t": "x"}


def test_literals_cut_in_the_middle():
    assert parse_partial('{"a": tr').value == {}
    assert parse_partial('{"a": true,').value == {"a": True}
    assert parse_partial('[nu').value == []


def test_empty_and_whitespace_input():
    assert parse_partial("").value is MISSING
    assert parse_partial("  \n").complete is False


def test_top_level_array_and_scalar():
    assert parse_partial("[1, 2, 3").value == [1, 2]
    assert parse_partial('"abc"').value == "abc"
    assert parse_partial("42").complete is False  # could be 420
    assert parse_partial("42 ").value == 42


@pytest.mark.parametrize(
    "bad",
    ['{"a" 1}', '{a: 1}', '{"a": 1 "b": 2}', '[1 2]', '{"a": 1} x', '{"a": @}', '{"t": "\\q"}', '{"a": 1.2.3,'],
)
def test_malformed_json_raises(bad):
    with pytest.raises(ValueError):
        parse_partial(bad)


def _random_json(rng, depth=0):
    kind = rng.choice(["int", "float", "str", "bool", "null", "obj", "arr"] if depth < 3 else ["int", "str", "bool"])
    if kind == "int":
        return rng.randint(-1000, 100000)
    if kind == "float":
        return round(rng.uniform(-50, 50), 3)
    if kind == "str":
        return "".join(rng.choice('abc xyz"\\\n\u0939\u093f\U0001F600') for _ in range(rng.randint(0, 8)))
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "arr":
        return [_random_json(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {f"k{i}": _random_json(rng, depth + 1) for i in range(rng.randint(0, 4))}


def _is_prefix_of(partial, whole):
    """Every value in ``partial`` must appear unchanged in ``whole``."""
    if isinstance(partial, dict):
        return isinstance(whole, dict) and all(k in whole and _is_prefix_of(v, whole[k]) for k, v in partial.items())
    if isinstance(partial, list):
        return (
            isinstance(whole, list)
            and len(partial) <= len(whole)
            and all(_is_prefix_of(p, w) for p, w in zip(partial, whole))
        )
    return partial == whole and type(partial) is type(whole)


def test_every_prefix_of_random_documents_is_safe():
    rng = random.Random(7)
    checked = 0
    for _ in range(150):
        doc = {"args": _random_json(rng), "n": rng.randint(0, 9)}
        text = json.dumps(doc, ensure_ascii=rng.random() < 0.5)
        for cut in range(len(text) + 1):
            r = parse_partial(text[:cut])  # must never raise on a truncated valid doc
            if r.value is not MISSING:
                assert _is_prefix_of(r.value, doc), (text[:cut], r.value)
            if cut < len(text):
                assert not r.complete or text[:cut].strip() == text.strip()
            checked += 1
        assert parse_partial(text).complete and parse_partial(text).value == doc
    assert checked > 5000


def test_partial_strings_are_a_prefix_of_the_final_string():
    rng = random.Random(11)
    for _ in range(80):
        s = "".join(rng.choice('ab "\\\u0939\U0001F600') for _ in range(rng.randint(1, 12)))
        text = json.dumps({"q": s}, ensure_ascii=rng.random() < 0.5)
        for cut in range(len(text)):
            v = parse_partial(text[:cut], allow_partial_strings=True).value
            if isinstance(v, dict) and "q" in v:
                assert s.startswith(v["q"]), (text[:cut], v)
