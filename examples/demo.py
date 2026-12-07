"""Replay a synthetic streamed tool call and print when each piece becomes usable.

Run:  python examples/demo.py
No network, no API key: the stream is made up in this file.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from stream_toolcall_parser import ArgReady, NameReady, ToolCallAssembler  # noqa: E402

ARGS = {"customer_id": "C-1042", "amount_rupees": 12500, "reason": "medical emergency, asked for a later date", "promise_date": "2026-12-20"}
TEXT = json.dumps(ARGS)


def main() -> None:
    asm = ToolCallAssembler(required={"log_promise": ["customer_id", "promise_date"]})
    deltas = [{"index": 0, "id": "call_demo", "function": {"name": "log_promise", "arguments": ""}}]
    deltas += [{"index": 0, "function": {"arguments": TEXT[i : i + 4]}} for i in range(0, len(TEXT), 4)]
    received = 0
    print(f"full argument text is {len(TEXT)} characters, sent 4 at a time\n")
    for d in deltas:
        received += len(d["function"]["arguments"])
        for e in asm.feed(d):
            if isinstance(e, NameReady):
                print(f"after {received:3d} chars: tool name known: {e.name}")
            elif isinstance(e, ArgReady):
                print(f"after {received:3d} chars: {e.key} = {e.value!r}")
    call = asm.finish()[0]
    print(f"\nstream ended: ok={call.ok} missing={call.missing}")
    print(json.dumps(call.arguments))


if __name__ == "__main__":
    main()
