# streaming-tool-call-parser

When an LLM streams a tool call, the arguments arrive as JSON text a few characters at a time. Most code waits for the last character, then calls `json.loads`. For a voice agent that wait is dead air. This package reads the stream as it comes and tells you the moment each argument is complete, so you can start the lookup, log the field, or say a filler line while the rest is still on the way.

Standard library only. Python 3.9+.

```
$ python examples/demo.py
after   4 chars: tool name known: log_promise
after  24 chars: customer_id = 'C-1042'
after  52 chars: amount_rupees = 12500
after 104 chars: reason = 'medical emergency, asked for a later date'
after 134 chars: promise_date = '2026-12-20'
```

## Use

```python
from stream_toolcall_parser import ToolCallAssembler, ArgReady, NameReady, deltas_from_openai_chunk

asm = ToolCallAssembler(required={"log_promise": ["customer_id", "promise_date"]})

for chunk in stream:                      # chat-completions style chunks (dicts)
    for delta in deltas_from_openai_chunk(chunk):
        for event in asm.feed(delta):
            if isinstance(event, ArgReady) and event.key == "customer_id":
                start_lookup(event.value)  # runs while the other arguments stream in

for call in asm.finish():                 # validates once the stream is over
    if call.ok:
        run_tool(call.name, call.arguments)
```

`parse_partial(text)` is the building block. It returns the values that are fully received and says whether the document is finished:

```python
parse_partial('{"city": "Pune", "days": 3')   # value={'city': 'Pune'}, complete=False
```

## What it does

- Joins deltas per call `index`, so parallel tool calls stay apart.
- Emits `NameReady` once, and `ArgReady` once per top-level argument, in the order they complete.
- Holds back anything that could still change: an open string, a number that could grow (`3` might become `30`), a half-written `true`.
- Handles escapes, `\uXXXX`, surrogate pairs (emoji) and Hindi text cut anywhere.
- Stops trusting a call after the first real syntax error and reports it in `finish()`.
- `finish()` flags non-JSON arguments, non-object arguments, truncated streams and missing required keys.
- Optional `allow_partial_strings` shows a string while it is still arriving (for display, not for acting on).

## Tests

```
pip install pytest
pytest -q
```

35 tests, including a check that every prefix of 150 random JSON documents parses without error and never returns a value that the full document does not contain, and that the result does not depend on how the stream is cut into pieces.

## Not tested, and limits

- Only checked against synthetic streams written for this repo. I have not run it against a live provider stream, so field names other than the chat-completions shape (`index`, `id`, `function.name`, `function.arguments`) are not covered. `deltas_from_openai_chunk` only reads `choices[].delta.tool_calls`.
- A tool call with a name and no arguments gets no `NameReady` event until you call `finish()`, because the name is only treated as final once arguments start or another delta arrives.
- Only top-level arguments produce events. A nested object is reported when the whole object is complete.
- An argument that appears twice in the JSON is reported once, with its first value, in events (`finish()` uses the standard `json.loads` rule: the last value wins).
- No schema validation beyond required keys.
- It is a parser, not an agent loop: it does not run tools, retry, or talk to any API.

MIT licensed.
