"""Command-line entry point: `uv run lucy "your question"`."""

import argparse
import sys

import anthropic

from lucy.llm.client import RefusalError, ask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lucy", description="Ask Lucy one question.")
    parser.add_argument("prompt", nargs="+", help="what to ask Lucy")
    parser.add_argument("-v", "--verbose", action="store_true", help="show model and token usage")
    args = parser.parse_args(argv)

    try:
        reply = ask(" ".join(args.prompt))
    except RefusalError as e:
        print(f"Lucy: {e}", file=sys.stderr)
        return 2
    except anthropic.AuthenticationError:
        print(
            "No valid credentials. Run `ant auth login` or set ANTHROPIC_API_KEY in .env.",
            file=sys.stderr,
        )
        return 1
    except anthropic.RateLimitError:
        print("Rate limited after retries. Try again later.", file=sys.stderr)
        return 1
    except anthropic.APIStatusError as e:
        print(
            f"API error {e.status_code}: {e.message} (request id: {e.request_id})", file=sys.stderr
        )
        return 1
    except anthropic.APIConnectionError:
        print("Network error. Check your internet connection.", file=sys.stderr)
        return 1

    print(reply.text)
    if args.verbose:
        print(
            f"\n[{reply.model} | in={reply.input_tokens} out={reply.output_tokens} "
            f"| stop={reply.stop_reason}]",
            file=sys.stderr,
        )
    return 0
