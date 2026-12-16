"""Unpack OpenWebText into one JSONL document per line.

Archive layout is two levels deep:

    openwebtext.tar.xz
      └── openwebtext/urlsf_subsetNN-M_data.xz     (~600 KB each)
            └── <docid>-<md5>.txt                  (~390 documents each)

Streams the outer archive rather than extracting it, so unpacking needs no
38 GB of scratch space and can run against a *partially downloaded* file --
the first N nested archives are complete and readable long before the 12.9 GB
transfer finishes. Truncation at the tail is expected and is reported, not
raised.

The inner filename is kept as the document id. It carries the crawl index and
an md5 of the URL, which makes it a stable identifier for Phase 17's overlap
analysis and for tracing any training window back to its source document.

Usage:
    python -m src.extract_openwebtext --limit 50000
    python -m src.extract_openwebtext            # everything available
"""

from __future__ import annotations

import argparse
import io
import json
import lzma
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "openwebtext"
ARCHIVE = RAW_DIR / "openwebtext.tar.xz"
OUT_JSONL = RAW_DIR / "documents.jsonl"


def iter_openwebtext(archive: Path, limit: int | None = None):
    """Yield (doc_id, text). Stops cleanly when the archive runs out."""
    n = 0
    truncated = False
    with lzma.open(archive, "rb") as raw:
        outer = tarfile.open(fileobj=raw, mode="r|")
        try:
            while (member := outer.next()) is not None:
                if not member.name.endswith("_data.xz"):
                    continue
                blob = outer.extractfile(member).read()
                inner = tarfile.open(fileobj=io.BytesIO(lzma.decompress(blob)), mode="r:")
                for info in inner.getmembers():
                    if not info.name.endswith(".txt"):
                        continue
                    text = inner.extractfile(info).read().decode("utf-8", "replace")
                    yield info.name[:-4], text
                    n += 1
                    if limit is not None and n >= limit:
                        return
        except (EOFError, lzma.LZMAError, tarfile.ReadError):
            # Expected while the download is still in flight: the final nested
            # archive is cut mid-stream. Everything yielded so far is complete.
            truncated = True
    if truncated:
        print(f"[extract] archive ends mid-stream (still downloading); {n:,} complete documents recovered")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", default=str(ARCHIVE))
    ap.add_argument("--out", default=str(OUT_JSONL))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = chars = 0
    with out.open("w", encoding="utf-8") as fh:
        for doc_id, text in iter_openwebtext(Path(args.archive), args.limit):
            fh.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")
            n += 1
            chars += len(text)
            if n % 20_000 == 0:
                print(f"[extract] {n:,} documents", flush=True)
    print(f"[extract] wrote {n:,} documents, {chars:,} chars -> {out}")
    print(f"[extract] mean document length: {chars/max(n,1):,.0f} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
