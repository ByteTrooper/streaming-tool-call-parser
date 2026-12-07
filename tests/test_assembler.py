import json

from stream_toolcall_parser import (
    ArgReady,
    NameReady,
    ToolCallAssembler,
    deltas_from_openai_chunk,
)


def chop(text, size):
    return [text[i : i + size] for i in range(0, len(text), size)]


def stream_one(name, args, size=3, index=0, call_id="call_1"):
    yield {"index": index, "id": call_id, "function": {"name": name, "arguments": ""}}
    for piece in chop(json.dumps(args), size):
        yield {"index": index, "function": {"arguments": piece}}


def test_events_fire_in_order_and_once():
    asm = ToolCallAssembler()
    events = []
    for d in stream_one("book_table", {"city": "Pune", "party": 4, "time": "19:30"}):
        events += asm.feed(d)
    assert events[0] == NameReady(0, "book_table")
    assert [e.key for e in events[1:]] == ["city", "party", "time"]
    assert [e.value for e in events[1:]] == ["Pune", 4, "19:30"]
    assert all(isinstance(e, ArgReady) and e.name == "book_table" for e in events[1:])


def test_event_fires_before_the_stream_ends():
    asm = ToolCallAssembler()
    args = json.dumps({"city": "Pune", "notes": "x" * 50})
    seen_at = None
    fed = ""
    for d in stream_one("book_table", {"city": "Pune", "notes": "x" * 50}, size=2):
        fed += d["function"]["arguments"]
        for e in asm.feed(d):
            if isinstance(e, ArgReady) and e.key == "city" and seen_at is None:
                seen_at = len(fed)
    assert seen_at is not None and seen_at < len(args) - 40


def test_chunk_size_does_not_change_the_result():
    args = {"a": 1, "b": {"c": [1, 2, {"d": "e"}]}, "f": "g h", "z": None}
    results = set()
    for size in (1, 2, 5, 7, 100):
        asm = ToolCallAssembler()
        keys = []
        for d in stream_one("t", args, size=size):
            keys += [e.key for e in asm.feed(d) if isinstance(e, ArgReady)]
        calls = asm.finish()
        results.add((tuple(keys), json.dumps(calls[0].arguments, sort_keys=True)))
    assert len(results) == 1
    assert list(results)[0][0] == ("a", "b", "f", "z")


def test_parallel_calls_are_kept_apart():
    asm = ToolCallAssembler()
    a = list(stream_one("weather", {"city": "Pune"}, index=0, call_id="c0"))
    b = list(stream_one("news", {"topic": "cricket", "n": 3}, index=1, call_id="c1"))
    interleaved = [x for pair in zip(a, b) for x in pair] + a[len(b) :] + b[len(a) :]
    for d in interleaved:
        asm.feed(d)
    calls = asm.finish()
    assert [(c.index, c.id, c.name) for c in calls] == [(0, "c0", "weather"), (1, "c1", "news")]
    assert calls[0].arguments == {"city": "Pune"}
    assert calls[1].arguments == {"topic": "cricket", "n": 3}
    assert all(c.ok for c in calls)


def test_split_function_name_is_joined():
    asm = ToolCallAssembler()
    events = []
    for d in [
        {"index": 0, "id": "c", "function": {"name": "get_", "arguments": ""}},
        {"index": 0, "function": {"name": "weather"}},
        {"index": 0, "function": {"arguments": '{"city": "Pune"}'}},
    ]:
        events += asm.feed(d)
    assert [e for e in events if isinstance(e, NameReady)] == [NameReady(0, "get_weather")]
    assert asm.finish()[0].name == "get_weather"


def test_snapshot_shows_progress_and_partial_strings():
    asm = ToolCallAssembler()
    asm.feed({"index": 0, "id": "c", "function": {"name": "say", "arguments": ""}})
    asm.feed({"index": 0, "function": {"arguments": '{"n": 2, "text": "hel'}})
    assert asm.snapshot()[0].arguments == {"n": 2}
    assert asm.snapshot(allow_partial_strings=True)[0].arguments == {"n": 2, "text": "hel"}


def test_truncated_arguments_are_reported_by_finish():
    asm = ToolCallAssembler()
    for d in stream_one("t", {"a": 1, "b": "long text here"}):
        asm.feed(d)
    asm2 = ToolCallAssembler()
    deltas = list(stream_one("t", {"a": 1, "b": "long text here"}))[:-3]  # stream cut off
    for d in deltas:
        asm2.feed(d)
    call = asm2.finish()[0]
    assert call.error and "not valid JSON" in call.error and not call.ok
    assert asm.finish()[0].ok


def test_malformed_json_stops_events_and_is_flagged():
    asm = ToolCallAssembler()
    events = []
    for piece in ['{"a": 1, ', '"b" 2}', ', "c": 3}']:
        events += asm.feed({"index": 0, "id": "c", "function": {"name": "t", "arguments": piece}})
    keys = [e.key for e in events if isinstance(e, ArgReady)]
    assert keys == ["a"]  # nothing after the break is trusted
    call = asm.finish()[0]
    assert call.error and not call.ok


def test_required_keys_are_checked_at_finish():
    asm = ToolCallAssembler(required={"book_table": ["city", "party"]})
    for d in stream_one("book_table", {"city": "Pune"}):
        asm.feed(d)
    call = asm.finish()[0]
    assert call.missing == ["party"] and not call.ok


def test_call_with_no_arguments():
    asm = ToolCallAssembler()
    asm.feed({"index": 0, "id": "c", "function": {"name": "hang_up", "arguments": ""}})
    call = asm.finish()[0]
    assert call.name == "hang_up" and call.arguments == {} and call.ok


def test_non_object_arguments_are_an_error():
    asm = ToolCallAssembler()
    asm.feed({"index": 0, "id": "c", "function": {"name": "t", "arguments": "[1, 2]"}})
    assert "not a JSON object" in asm.finish()[0].error


def test_openai_chunk_helper():
    chunk = {
        "choices": [
            {"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "t", "arguments": '{"a"'}}]}},
            {"delta": {"content": "hi"}},
        ]
    }
    assert deltas_from_openai_chunk(chunk) == [
        {"index": 0, "id": "c", "function": {"name": "t", "arguments": '{"a"'}}
    ]
    assert deltas_from_openai_chunk({"choices": []}) == []
    assert deltas_from_openai_chunk({}) == []
