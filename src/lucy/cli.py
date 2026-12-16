"""Command-line entry point: `uv run lucy "your question"`."""

import argparse
import sys

import ollama

from lucy.llm.client import LLMUnavailableError, ask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lucy", description="Ask Lucy one question.")
    parser.add_argument("prompt", nargs="+", help="what to ask Lucy")
    parser.add_argument("-v", "--verbose", action="store_true", help="show model, tokens, time")
    args = parser.parse_args(argv)

    # Windows consoles default to a legacy code page; LLM output often has Unicode.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        reply = ask(" ".join(args.prompt))
    except LLMUnavailableError as e:
        print(f"Lucy is offline: {e}", file=sys.stderr)
        return 1
    except ollama.ResponseError as e:
        print(f"Ollama error {e.status_code}: {e.error}", file=sys.stderr)
        return 1
    except TimeoutError:
        print(
            "The model took too long. Raise LUCY_TIMEOUT or use a smaller model.", file=sys.stderr
        )
        return 1

    print(reply.text)
    if reply.stop_reason == "length":
        print("\n[reply cut off: raise LUCY_MAX_TOKENS]", file=sys.stderr)
    if args.verbose:
        print(
            f"\n[{reply.model} | in={reply.input_tokens} out={reply.output_tokens} "
            f"| {reply.seconds:.1f}s | stop={reply.stop_reason}]",
            file=sys.stderr,
        )
    return 0
