"""Download the evaluation datasets for Phases 10-16.

None of these are training data. GPT-2 trains on WebText only; everything here
is scored by a frozen checkpoint.

Source choice was forced by the network. On this machine a FortiGate re-signs
TLS for huggingface.co and every hf.co CDN host, so the usual `datasets` route
is unavailable. Every URL below was verified reachable from here, and several
are the *canonical* sources rather than HF mirrors -- LAMBADA in particular is
OpenAI's own published evaluation file, the exact one used for the paper's
numbers, which is a better provenance than a third-party copy.

Datasets, and what each phase does with them:

  P10 CBT      parl.ai      21-sentence cloze, 10 candidates, CN and NE subsets
  P11 LAMBADA  openaipublic predict the final word of a passage
  P12 WSC273   cs.nyu.edu   Winograd schemas, 273 examples, pronoun resolution
  P13 CoQA     stanford     conversational reading comprehension, F1
  P14 CNN/DM   drive/github summarization with the TL;DR: prompt
  P15 WMT-14   statmt.org   En-Fr / Fr-En translation, BLEU
  P16 NQ-open  github       short-answer QA, exact match

CNN/DailyMail is the one awkward case: the article archive lives on Google
Drive behind a confirmation interstitial, so it needs the token dance below.
The url_lists come from GitHub and are used to reconstruct the standard split.

Usage:
    python -m src.download_eval_data --list
    python -m src.download_eval_data --all
    python -m src.download_eval_data --only lambada wsc273
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
MANIFEST = EVAL_DIR / "manifest.json"

DATASETS: dict[str, dict] = {
    "cbt": {
        "phase": 10, "name": "Children's Book Test",
        "urls": {"cbt.tar.gz": "http://parl.ai/downloads/cbt/cbt.tar.gz"},
        "extract": "cbt.tar.gz",
        "note": "CN (common noun) and NE (named entity) subsets are scored separately. "
                "The paper reports validation numbers because The Jungle Book, a test book, overlapped WebText.",
    },
    "lambada": {
        "phase": 11, "name": "LAMBADA",
        "urls": {
            "lambada_test.jsonl": "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl",
            "lambada_development.jsonl": "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_development.jsonl",
        },
        "note": "OpenAI's own published evaluation file — the same one behind the paper's numbers.",
    },
    "wsc273": {
        "phase": 12, "name": "Winograd Schema Challenge",
        "urls": {"WSCollection.xml": "https://cs.nyu.edu/~davise/papers/WinogradSchemas/WSCollection.xml"},
        "note": "273 examples only. Every reported accuracy needs a binomial confidence interval "
                "and the exact number correct: 1% is under 3 examples.",
    },
    "coqa": {
        "phase": 13, "name": "CoQA",
        "urls": {
            "coqa-dev-v1.0.json": "https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json",
        },
        "note": "Dev only. The paper reports 55 F1 with no training on CoQA's 127k+ QA pairs.",
    },
    "cnn_dailymail": {
        "phase": 14, "name": "CNN/DailyMail",
        "urls": {
            "all_test.txt": "https://raw.githubusercontent.com/abisee/cnn-dailymail/master/url_lists/all_test.txt",
            "all_val.txt": "https://raw.githubusercontent.com/abisee/cnn-dailymail/master/url_lists/all_val.txt",
        },
        "gdrive": {"cnn_stories.tgz": "0BwmD_VLjROrfTHk4NFg2SndKcjQ",
                   "dailymail_stories.tgz": "0BwmD_VLjROrfM1BxdkxVaTY2bWs"},
        "note": "Article archives live on Google Drive behind a confirmation interstitial.",
    },
    "wmt14": {
        "phase": 15, "name": "WMT-14 En-Fr",
        "urls": {"test-full.tgz": "https://www.statmt.org/wmt14/test-full.tgz"},
        "extract": "test-full.tgz",
        "note": "Paper reports 5 BLEU En->Fr and 11.5 BLEU Fr->En. The prompt carries example "
                "pairs, so this is in-context few-shot, not zero-example.",
    },
    "nq_open": {
        "phase": 16, "name": "Natural Questions (open, short answers)",
        "urls": {
            "NQ-open.dev.jsonl": "https://raw.githubusercontent.com/google-research-datasets/natural-questions/master/nq_open/NQ-open.dev.jsonl",
            "NQ-open.train.jsonl": "https://raw.githubusercontent.com/google-research-datasets/natural-questions/master/nq_open/NQ-open.train.jsonl",
        },
        "note": "NQ-open short answers, not the 42GB full NQ: the paper measures exact match on "
                "short answers, and the GCS bucket for full NQ returns 403 here anyway. "
                "Train split is for seeding the few-shot QA format, never for parameter updates.",
    },
}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    [cached] {dest.name}")
        return True
    rc = subprocess.run(["curl", "-sL", "-f", "--retry", "5", "--retry-delay", "3",
                         "-o", str(dest), url])
    if rc.returncode != 0:
        print(f"    [FAIL] {url}", file=sys.stderr)
        dest.unlink(missing_ok=True)
        return False
    print(f"    [ok] {dest.name}  {dest.stat().st_size:,} bytes")
    return True


def fetch_gdrive(file_id: str, dest: Path) -> bool:
    """Google Drive serves a confirmation page for large files instead of the
    file. Capture the confirm token from that page and re-request with it."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    [cached] {dest.name}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    cookies = dest.with_suffix(".cookies")
    base = "https://drive.usercontent.google.com/download"
    page = subprocess.run(
        ["curl", "-sL", "-c", str(cookies), f"{base}?id={file_id}&export=download"],
        capture_output=True, text=True).stdout
    token = None
    m = re.search(r'name="confirm"\s+value="([^"]+)"', page) or re.search(r"confirm=([0-9A-Za-z_-]+)", page)
    if m:
        token = m.group(1)
    url = f"{base}?id={file_id}&export=download" + (f"&confirm={token}" if token else "")
    rc = subprocess.run(["curl", "-sL", "-b", str(cookies), "-o", str(dest), url])
    cookies.unlink(missing_ok=True)
    ok = rc.returncode == 0 and dest.exists() and dest.stat().st_size > 1_000_000
    if not ok:
        print(f"    [FAIL] gdrive {file_id} — needs a manual download", file=sys.stderr)
        dest.unlink(missing_ok=True)
        return False
    print(f"    [ok] {dest.name}  {dest.stat().st_size:,} bytes")
    return True


def extract(archive: Path, into: Path) -> None:
    print(f"    [extract] {archive.name}")
    if archive.suffix in {".tgz", ".gz"} or archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as tf:
            tf.extractall(into, filter="data")
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(into)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list or (not a.all and not a.only):
        print(f"{'key':16}{'phase':>6}  {'name':40} files")
        for k, d in DATASETS.items():
            n = len(d["urls"]) + len(d.get("gdrive", {}))
            print(f"{k:16}{d['phase']:>6}  {d['name']:40} {n}")
        return 0

    keys = list(DATASETS) if a.all else a.only
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

    for key in keys:
        if key not in DATASETS:
            print(f"unknown dataset {key!r}", file=sys.stderr)
            continue
        d = DATASETS[key]
        out = EVAL_DIR / key
        print(f"\n[{key}] phase {d['phase']} — {d['name']}")
        files = {}
        for fname, url in d["urls"].items():
            if fetch(url, out / fname):
                files[fname] = {"url": url, "bytes": (out / fname).stat().st_size,
                                "sha256": sha256_file(out / fname)}
        for fname, fid in d.get("gdrive", {}).items():
            if fetch_gdrive(fid, out / fname):
                files[fname] = {"gdrive_id": fid, "bytes": (out / fname).stat().st_size,
                                "sha256": sha256_file(out / fname)}
        if d.get("extract") and (out / d["extract"]).exists():
            extract(out / d["extract"], out)
        manifest[key] = {"phase": d["phase"], "name": d["name"], "note": d["note"],
                         "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "files": files, "is_training_data": False}
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n[manifest] {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
