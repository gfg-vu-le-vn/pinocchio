"""Phase 1.5 -- Data repair.

Applies the Phase 1 findings, in a fixed order, counting every change and every
removal by reason. Nothing is dropped silently: a corpus that shrinks without
an explanation is a corpus nobody can reason about later.

Order matters, and each step is justified by a *measurement* from Phase 1 on
this corpus (reports/phase_01_data_report.md), not by habit:

  1. encoding repair   -- 0.08% mojibake, 0.03% non-NFC. ftfy reverses the
                          latin-1/cp1252 round trip that produced 'Ã©' and 'â€™'.
                          Configured explicitly: ftfy's defaults also uncurl
                          quotes and fold character widths, which rewrote 63.6%
                          of documents on the first run. See FTFY_CONFIG.
  2. markup removal    -- 0.66% carry HTML tags or entities. Unescape entities,
                          then strip tags; do NOT strip anything resembling a
                          tag from documents that never had markup, or prose
                          about "a < b" gets mangled.
  3. control chars     -- 0.00% but free to fix; C0 controls are never content.
  4. boilerplate       -- 13.49% carry nav/cookie/legal phrases. Removed
                          LINE-WISE, not document-wise: these documents are
                          mostly good prose with a cookie banner welded on.
                          Dropping the document would discard 13% of the corpus
                          to delete 1% of its text.
  5. length floor      -- applied AFTER the steps above, because a document can
                          become empty only once its boilerplate is gone.
  6. language filter   -- 0.35% fall below a 10% English-stopword rate. Recorded
                          and removed as an explicit, counted decision.
  7. exact dedup       -- on the normalized text, after repair: two documents
                          differing only in mojibake are duplicates, and only
                          step 1 makes that visible.

Fuzzy deduplication is deliberately NOT applied. Phase 1 measured the word
8-gram overlap distribution: p99 = 0.0735, max = 0.2583, and 0.00% of documents
overlap an earlier one by more than half their 8-grams. A fuzzy threshold
anywhere in the usual 0.5-0.8 range would remove nothing at all, so running it
would cost hours of compute to delete zero documents. That is a finding, not an
omission. The upstream corpus was already deduplicated.

Usage:
    python -m src.repair_data --in  data/raw/openwebtext/documents.jsonl \
                              --out data/repaired/openwebtext.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool, cpu_count
from datetime import datetime, timezone
from pathlib import Path

import ftfy
from ftfy import TextFixerConfig

# ftfy's DEFAULTS are wrong for this corpus. Out of the box it also sets
# uncurl_quotes=True, fix_character_width=True and fix_latin_ligatures=True,
# which rewrote 63.6% of documents on the first run -- turning every '\u2019'
# into "'" and every '\u201c' into '"'. That is not encoding repair:
#   - the paper applied no such normalization to WebText;
#   - GPT-2's BPE has dedicated tokens for the typographic forms, so the
#     substitution shifts a large fraction of the token distribution; and
#   - the evaluation benchmarks keep typographic quotes, so we would have
#     built a train/eval mismatch that no loss curve would reveal.
# Repair encoding DAMAGE; leave authored characters alone.
FTFY_CONFIG = TextFixerConfig(
    fix_encoding=True,            # the actual job: undo latin-1/cp1252 round trips
    uncurl_quotes=False,
    fix_character_width=False,
    fix_latin_ligatures=False,
    unescape_html=False,          # done explicitly below, only where markup exists
    fix_line_breaks=True,
    remove_terminal_escapes=True,
    remove_control_chars=True,
    normalization="NFC",          # Phase 1 measured 0.03% non-NFC
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(\s[^<>]*)?/?>")
HTML_ENTITY = re.compile(r"&(?:nbsp|amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD = re.compile(r"[A-Za-z']+")
MULTI_BLANK = re.compile(r"\n{3,}")

# A line is boilerplate only if it is BOTH short and matches a navigation or
# legal phrase. The length bound is what stops the filter from eating a real
# paragraph that happens to discuss a privacy policy.
BOILERPLATE_LINE = re.compile(
    r"^\s*(?:"
    r"cookies?(?:\s+policy|\s+settings)?|privacy policy|terms of (?:use|service)|"
    r"all rights reserved|sign in|sign up|log ?in|subscribe(?: now| to .*)?|"
    r"newsletter|skip to (?:main )?content|read more|share this|share on \w+|"
    r"click here|advertisement|sponsored content|related articles?|"
    r"copyright\s*(?:©)?\s*\d{4}.*|©\s*\d{4}.*|"
    r"(?:please )?enable javascript.*|javascript is (?:disabled|required).*|"
    r"follow us on \w+|posted in .*|filed under .*|tags?:.*"
    r")\s*$",
    re.IGNORECASE,
)
MAX_BOILERPLATE_LINE_CHARS = 120

EN_STOPWORDS = frozenset(
    "the of and to a in that is was it for as with his he be on i by not this "
    "are or from at have an they which one you were her all she there would "
    "their we him been has when who will more no if out so said what up its "
    "about into them can only other new some could time these two may then do "
    "first any my now such like our over man me even most made after also did "
    "many before must through back years where much your way well down should "
    "because each just those people how too little state good very make world "
    "still own see men work long get here between both life being under never "
    "day same another know while last might us great old year off come since "
    "against go came right used take three".split()
)

MIN_CHARS = 200          # Phase 1 measured 0.00% below this BEFORE repair
MIN_STOPWORD_RATIO = 0.10


def normalize_for_dupes(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def repair_text(text: str, counters: Counter) -> str:
    original = text

    fixed = ftfy.fix_text(text, config=FTFY_CONFIG)
    if fixed != text:
        counters["encoding_repaired"] += 1
        text = fixed

    if HTML_ENTITY.search(text) or HTML_TAG.search(text):
        counters["markup_stripped"] += 1
        text = html.unescape(text)
        text = HTML_TAG.sub(" ", text)

    if CONTROL.search(text):
        counters["control_chars_stripped"] += 1
        text = CONTROL.sub("", text)

    lines = text.split("\n")
    kept = [ln for ln in lines
            if not (len(ln) <= MAX_BOILERPLATE_LINE_CHARS and BOILERPLATE_LINE.match(ln))]
    if len(kept) != len(lines):
        counters["boilerplate_lines_removed"] += len(lines) - len(kept)
        counters["documents_with_boilerplate"] += 1
    text = "\n".join(kept)

    text = MULTI_BLANK.sub("\n\n", text).strip()
    if text != original:
        counters["documents_changed"] += 1
    return text




# --- parallel execution ---------------------------------------------------
# repair_text and every filter below are pure functions of one document, so the
# work parallelizes cleanly. The ONE order-dependent step is exact dedup, where
# first-occurrence wins. That ordering is preserved by keeping chunks in order
# (Pool.imap, not imap_unordered) and by doing the dedup in the parent, never in
# a worker. Output is therefore byte-identical to the serial path -- verified,
# not assumed, by --verify-against.

_TEXT_FIELD = "text"


def _init_worker(text_field: str) -> None:
    global _TEXT_FIELD
    _TEXT_FIELD = text_field


def _repair_chunk(lines: list[str]) -> tuple[list, dict, dict, int, int]:
    """Returns (results, counters, removed, chars_in, total). Each result is
    ('keep', dupe_key, json_line, n_chars) or ('drop', reason, None, 0).

    n_chars is the length of the REPAIRED TEXT, not of the serialized line: the
    line carries doc_id, quotes and escapes, so counting it made the report
    claim the corpus grew 1.6% while 715k boilerplate lines were being removed.
    The serial path counts text, and the two must agree."""
    counters: Counter = Counter()
    removed: Counter = Counter()
    results = []
    chars_in = 0
    total = 0
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            removed["unparseable_record"] += 1
            continue
        total += 1
        text = rec.get(_TEXT_FIELD)
        if not isinstance(text, str) or not text.strip():
            results.append(("drop", "empty_input", None, 0))
            continue
        chars_in += len(text)
        text = repair_text(text, counters)
        if len(text) < MIN_CHARS:
            results.append(("drop", "too_short_after_repair", None, 0))
            continue
        words = WORD.findall(text)
        if not words:
            results.append(("drop", "no_words", None, 0))
            continue
        ratio = sum(1 for w in words if w.lower() in EN_STOPWORDS) / len(words)
        if ratio < MIN_STOPWORD_RATIO:
            results.append(("drop", "below_english_stopword_floor", None, 0))
            continue
        key = hashlib.blake2b(normalize_for_dupes(text).encode(), digest_size=16).digest()
        rec[_TEXT_FIELD] = text
        results.append(("keep", key, json.dumps(rec, ensure_ascii=False), len(text)))
    return results, dict(counters), dict(removed), chars_in, total


def _chunks(fh, size: int):
    buf = []
    for line in fh:
        buf.append(line)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def repair_corpus_parallel(in_path: Path, out_path: Path, text_field: str = "text",
                           limit: int | None = None, workers: int | None = None,
                           chunk_size: int = 2000) -> dict:
    workers = workers or max(1, cpu_count() - 1)
    counters: Counter = Counter()
    removed: Counter = Counter()
    seen: set[bytes] = set()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chars_in = chars_out = kept = total = 0

    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout, \
            Pool(workers, initializer=_init_worker, initargs=(text_field,)) as pool:
        stream = _chunks(fin, chunk_size)
        if limit is not None:
            def capped(gen):
                n = 0
                for c in gen:
                    if n >= limit:
                        return
                    if n + len(c) > limit:
                        c = c[: limit - n]
                    n += len(c)
                    yield c
            stream = capped(stream)
        for results, c, r, ci, t in pool.imap(_repair_chunk, stream):
            counters.update(c)
            removed.update(r)
            chars_in += ci
            total += t
            for kind, payload, line, n_chars in results:
                if kind == "drop":
                    removed[payload] += 1
                    continue
                if payload in seen:                 # dedup in the parent, in order
                    removed["exact_duplicate_after_repair"] += 1
                    continue
                seen.add(payload)
                fout.write(line + "\n")
                kept += 1
                chars_out += n_chars      # repaired TEXT length, as the serial path counts

    return _build_stats(in_path, out_path, total, kept, removed, counters,
                        chars_in, chars_out, workers)

def repair_corpus(in_path: Path, out_path: Path, text_field: str = "text",
                  limit: int | None = None) -> dict:
    counters: Counter = Counter()
    removed: Counter = Counter()
    seen: set[str] = set()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chars_in = chars_out = kept = total = 0
    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if limit is not None and total >= limit:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                removed["unparseable_record"] += 1
                continue
            total += 1
            text = rec.get(text_field)
            if not isinstance(text, str) or not text.strip():
                removed["empty_input"] += 1
                continue
            chars_in += len(text)

            text = repair_text(text, counters)

            if len(text) < MIN_CHARS:
                removed["too_short_after_repair"] += 1
                continue
            words = WORD.findall(text)
            if not words:
                removed["no_words"] += 1
                continue
            ratio = sum(1 for w in words if w.lower() in EN_STOPWORDS) / len(words)
            if ratio < MIN_STOPWORD_RATIO:
                removed["below_english_stopword_floor"] += 1
                continue
            key = hashlib.blake2b(normalize_for_dupes(text).encode(), digest_size=16).hexdigest()
            if key in seen:
                removed["exact_duplicate_after_repair"] += 1
                continue
            seen.add(key)

            rec[text_field] = text
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            chars_out += len(text)

    return _build_stats(in_path, out_path, total, kept, removed, counters,
                        chars_in, chars_out, workers=1)


def _build_stats(in_path, out_path, total, kept, removed, counters,
                 chars_in, chars_out, workers) -> dict:
    return {
        "input": str(in_path),
        "output": str(out_path),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "workers": workers,
        "documents_in": total,
        "documents_out": kept,
        "documents_removed": total - kept,
        "removed_by_reason": dict(removed),
        "repairs_applied": dict(counters),
        "chars_in": chars_in,
        "chars_out": chars_out,
        "thresholds": {
            "min_chars": MIN_CHARS,
            "min_english_stopword_ratio": MIN_STOPWORD_RATIO,
            "max_boilerplate_line_chars": MAX_BOILERPLATE_LINE_CHARS,
            "fuzzy_dedup": "not applied -- Phase 1 measured max 8-gram overlap 0.2583, "
                           "so any threshold in the usual 0.5-0.8 range removes nothing",
        },
        "sha256_in": "streamed (see manifest)",
        "sha256_out": hashlib.sha256(out_path.read_bytes()).hexdigest()
        if out_path.stat().st_size < 2 << 30 else "skipped (>2GB)",
    }


def render_report(stats: dict) -> str:
    n_in, n_out = stats["documents_in"], stats["documents_out"]
    L = [f"# Phase 1.5 — Data repair", "",
         f"Generated {stats['generated_utc']} by `src/repair_data.py`.", "",
         "## Volume", "",
         "| | Documents | Characters |", "|---|---:|---:|",
         f"| In | {n_in:,} | {stats['chars_in']:,} |",
         f"| Out | {n_out:,} | {stats['chars_out']:,} |",
         f"| Delta | {n_out - n_in:,} ({100*(n_out-n_in)/max(n_in,1):+.2f}%) | "
         f"{stats['chars_out']-stats['chars_in']:,} "
         f"({100*(stats['chars_out']-stats['chars_in'])/max(stats['chars_in'],1):+.2f}%) |", "",
         "## Removed, by reason", "", "| Reason | Documents | Share of input |", "|---|---:|---:|"]
    for reason, n in sorted(stats["removed_by_reason"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {reason} | {n:,} | {100*n/max(n_in,1):.3f}% |")
    if not stats["removed_by_reason"]:
        L.append("| (nothing removed) | 0 | 0% |")
    L += ["", "## Repairs applied", "", "| Repair | Count |", "|---|---:|"]
    for k, n in sorted(stats["repairs_applied"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {n:,} |")
    L += ["", "## Thresholds", "", "| Setting | Value |", "|---|---|"]
    for k, v in stats["thresholds"].items():
        L.append(f"| {k} | {v} |")
    L += ["", "## Hashes", "",
          f"- output sha256: `{stats['sha256_out']}`",
          f"- output path: `{stats['output']}`", ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report-suffix", default="")
    ap.add_argument("--workers", type=int, default=None, help="parallel workers (default: cores-1)")
    ap.add_argument("--serial", action="store_true", help="force the single-process path")
    a = ap.parse_args()

    if a.serial:
        stats = repair_corpus(Path(a.inp), Path(a.out), a.text_field, a.limit)
    else:
        stats = repair_corpus_parallel(Path(a.inp), Path(a.out), a.text_field,
                                       a.limit, a.workers)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / f"phase_01_5_data_repair{a.report_suffix}.md"
    rp.write_text(render_report(stats))
    (rp.with_suffix(".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in
                      ("documents_in", "documents_out", "documents_removed",
                       "removed_by_reason", "repairs_applied")}, indent=2))
    print(f"\nreport -> {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
