"""Download the substitute pretraining corpus for the GPT-2 reproduction.

The paper's WebText -- 8M documents from 45M outbound Reddit links with at
least 3 karma, ~40GB after cleaning, Wikipedia removed, link cutoff December
2017 -- was never released. This project uses **OpenWebText** (Gokaslan &
Cohen, 2019) as a *substitute*. It is a substitute, not WebText, and must never
be called WebText in a report.

OpenWebText is the closest available substitute because it reproduces WebText's
*mechanism* rather than approximating its output: the same Reddit-karma filter
over the same outbound-link scrape, at roughly the same scale (~8M documents,
~38GB of text, ~9B GPT-2 BPE tokens). What is not guaranteed to match is the
link cutoff date and whether Wikipedia was removed -- Phase 1 must measure
both rather than assume them.

Hosted on Zenodo (record 3834942, CC-0). Zenodo matters here for a practical
reason as well: on this network a FortiGate re-signs TLS for huggingface.co and
every hf.co CDN host, so Hugging Face is unreachable without the intercepting
CA, while Zenodo is not inspected.

Usage:
    python -m src.download_data --check      # environment preflight only
    python -m src.download_data              # download (resumable) + verify md5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ZENODO_RECORD = "3834942"
CORPUS_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/openwebtext.tar.xz/content"
EXPECTED_MD5 = "de5b8055484816de0640e928cf81099d"   # from the Zenodo record API
EXPECTED_BYTES = 12_880_027_468

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DIR = DATA_ROOT / "raw" / "openwebtext"
ARCHIVE = RAW_DIR / "openwebtext.tar.xz"
MANIFEST_PATH = RAW_DIR / "manifest.json"


def file_md5(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def preflight() -> list[str]:
    """Report every blocking condition at once instead of failing one at a time."""
    problems: list[str] = []

    if not Path("/media/vule/data/pinocchio").is_dir():
        problems.append(
            "/media/vule/data/pinocchio is not present -- the HDD is probably "
            "unmounted. Fix with: udisksctl mount -b /dev/sda1"
        )
    elif not os.access("/media/vule/data/pinocchio", os.W_OK):
        problems.append("/media/vule/data/pinocchio exists but is not writable")

    if not DATA_ROOT.is_symlink():
        problems.append(f"{DATA_ROOT} should be a symlink onto the HDD")

    try:
        free = os.statvfs(DATA_ROOT)
        free_bytes = free.f_bavail * free.f_frsize
        # archive + extracted text, with headroom for the tokenized streams
        needed = EXPECTED_BYTES + 45_000_000_000
        if free_bytes < needed:
            problems.append(f"need ~{needed/1e9:.0f} GB free, have {free_bytes/1e9:.0f} GB")
    except OSError as exc:
        problems.append(f"cannot stat {DATA_ROOT}: {exc}")

    rc = subprocess.run(
        ["curl", "-sI", "-o", "/dev/null", "-w", "%{http_code}", CORPUS_URL],
        capture_output=True, text=True, timeout=60,
    )
    if rc.stdout.strip() not in {"200", "302", "206"}:
        problems.append(f"Zenodo unreachable (HTTP {rc.stdout.strip() or 'no response'}): {rc.stderr[:120]}")

    return problems


def download() -> Path:
    """Resumable download. curl -C - restarts from the byte already on disk, so
    a dropped connection on a 12.9 GB transfer does not cost the whole file."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] {CORPUS_URL}\n[download] -> {ARCHIVE}", flush=True)
    subprocess.run(
        ["curl", "-L", "-C", "-", "--retry", "10", "--retry-delay", "5",
         "-o", str(ARCHIVE), CORPUS_URL],
        check=True,
    )
    return ARCHIVE


def verify(write_manifest: bool = True) -> dict:
    if not ARCHIVE.exists():
        raise SystemExit(f"{ARCHIVE} does not exist")
    size = ARCHIVE.stat().st_size
    if size != EXPECTED_BYTES:
        raise SystemExit(f"incomplete: {size:,} of {EXPECTED_BYTES:,} bytes -- rerun to resume")
    print("[verify] computing md5 over 12.9 GB ...", flush=True)
    got = file_md5(ARCHIVE)
    if got != EXPECTED_MD5:
        raise SystemExit(f"md5 mismatch: got {got}, expected {EXPECTED_MD5}")

    manifest = {
        "corpus_name": "OpenWebText",
        "substitute_for": "WebText (never released)",
        "is_webtext": False,
        "mechanism": "outbound Reddit links with >=3 karma -- same filter as WebText",
        "source": f"Zenodo record {ZENODO_RECORD}",
        "url": CORPUS_URL,
        "license": "CC-0",
        "bytes": size,
        "md5": got,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "unverified_vs_paper": [
            "link cutoff date (paper: December 2017)",
            "whether Wikipedia was removed (paper: removed)",
        ],
    }
    if write_manifest:
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[verify] md5 OK\n[manifest] {MANIFEST_PATH}")
    return manifest


def progress() -> None:
    have = ARCHIVE.stat().st_size if ARCHIVE.exists() else 0
    pctg = 100 * have / EXPECTED_BYTES
    print(f"{have/1e9:.2f} GB of {EXPECTED_BYTES/1e9:.2f} GB ({pctg:.1f}%)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="run the preflight and exit")
    ap.add_argument("--progress", action="store_true", help="report bytes downloaded so far")
    ap.add_argument("--verify", action="store_true", help="verify md5 of an existing archive")
    args = ap.parse_args()

    if args.progress:
        progress()
        return 0
    if args.verify:
        verify()
        return 0

    problems = preflight()
    if problems:
        print("preflight FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("preflight OK")
    if args.check:
        return 0

    download()
    verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
