"""When would the loop guard (generate.LoopGuard) stop these traces? Offline, on saved tokens.json.

A trace is stuck when its last `window` tokens repeat with a period of at most `max_period` tokens
(e.g. " 0" forever). Prints, per run, the token where the guard fires (or "never") and the tokens
it saves, for a few settings. Normal outputs must say "never".

    scripts/uv-dev.sh run --no-project python -I bench/eval/loop_check.py bench/out/*/*/tokens.json
"""

import json
import sys
from pathlib import Path

SETTINGS = [(128, 4), (256, 8), (256, 16), (512, 32)]


def fires_at(tokens: list[int], window: int, max_period: int) -> int | None:
    for end in range(window + max_period, len(tokens) + 1):
        tail = tokens[end - window - max_period : end]
        for period in range(1, max_period + 1):
            if tail[-window:] == tail[-window - period : len(tail) - period]:
                return end
    return None


def main() -> None:
    print(f"{'run':<44} {'tokens':>6}  " + "  ".join(f"w{w}/p{p}".rjust(16) for w, p in SETTINGS))
    for path in map(Path, sys.argv[1:]):
        tokens = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        for w, p in SETTINGS:
            at = fires_at(tokens, w, p)
            cells.append(("never" if at is None else f"{at} (-{len(tokens) - at})").rjust(16))
        print(f"{str(path.parent)[-44:]:<44} {len(tokens):>6}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
