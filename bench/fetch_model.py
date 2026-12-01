"""Download the pinned model files of a catalog entry, resumable, sha256-checked.

Development stand-in for the app's model manager (MASTER_PLAN Phase 1). Standard library only:
    scripts/uv-dev.sh run --no-project --python 3.12 python -I bench/fetch_model.py \
        --catalog catalog/unlimited-svg.toml --dest models
A file already present with the right size is only re-hashed; a `.part` file is resumed.
"""

import argparse
import hashlib
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK * 8):
            h.update(block)
    return h.hexdigest()


def download(url: str, part: Path, size: int) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "limn-dev/0.1"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if have and response.status != 206:
            have = 0  # the server ignored the range: start over
        mode = "ab" if have else "wb"
        started, last = time.monotonic(), 0.0
        done = have
        with part.open(mode) as out:
            while block := response.read(CHUNK):
                out.write(block)
                done += len(block)
                now = time.monotonic()
                if now - last > 5 or done == size:
                    rate = (done - have) / max(now - started, 1e-6) / 1e6
                    print(f"  {part.name}: {done / 1e9:6.2f} / {size / 1e9:.2f} GB  {rate:6.1f} MB/s",
                          flush=True)
                    last = now


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--dest", required=True, type=Path, help="the models folder")
    parser.add_argument("--only", nargs="*", help="file names to fetch (default: all)")
    args = parser.parse_args()

    entry = tomllib.loads(args.catalog.read_text(encoding="utf-8"))
    folder = args.dest / entry["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/"
    failed = 0
    for item in entry["files"]:
        name, size, digest = item["file"], item["size"], item["sha256"]
        if args.only and name not in args.only:
            continue
        target = folder / name
        if target.exists() and target.stat().st_size == size:
            ok = sha256_of(target) == digest
            print(f"{'ok  ' if ok else 'BAD '} {name} (present)", flush=True)
            failed += not ok
            continue
        part = target.with_name(target.name + ".part")
        for attempt in range(1, 6):
            try:
                download(base + name, part, size)
                break
            except OSError as error:  # network errors: resume from what is on disk
                print(f"  {name}: {error}; retry {attempt}/5", flush=True)
                time.sleep(5 * attempt)
        if not part.exists() or part.stat().st_size != size:
            print(f"BAD  {name}: incomplete", flush=True)
            failed += 1
            continue
        if sha256_of(part) != digest:
            print(f"BAD  {name}: sha256 mismatch (kept as {part.name})", flush=True)
            failed += 1
            continue
        part.replace(target)
        print(f"ok   {name}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
