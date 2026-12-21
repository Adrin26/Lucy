# Evals

Test sets for things a unit test cannot check: what the model decides.

| File | Use |
|---|---|
| `routing_dev.jsonl` | Tune prompts against this one. |
| `routing_test.jsonl` | **Held out.** Written before Phase 7 was built. Score it, never tune on it. |

Each line: `messages` (user, Lucy, user, ...; the last one is routed) and `expected` (the
acceptable sequences of specialists). Run with `uv run python -m lucy.evals routing`.

Scores so far (qwen2.5:7b): Phase 6 router 88% dev / 70% test; Phase 7 supervisor 100% dev /
88% test at the first score. The test set was scored a second time after an unrelated change
(90%), so for the next phase, write fresh test cases before you tune.

If you change a prompt because of a test-set failure, the test score no longer measures
anything: move that case to the dev set and write a fresh one.
