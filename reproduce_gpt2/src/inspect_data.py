"""Phase 1 -- Become One With the Data.

Answers the seven questions in the README's Phase 1 table over a real corpus,
and writes `reports/phase_01_data_report.md` plus a plain-text dump for the
*manual* reading the phase actually requires. A tool cannot do the manual
inspection; it can only make 200+ documents cheap to read and flag where to
look first.

Reads either parquet shards or the `{"text": ...}` JSONL layout
used elsewhere in this repo, so the same code path is exercised on offline
corpora before the substitute web corpus arrives.

Usage:
    python -m src.inspect_data --path data/raw/openwebtext/documents.jsonl --name OpenWebText
    python -m src.inspect_data --path some.jsonl --limit 20000 --report-suffix wikitext2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

# --- detectors -------------------------------------------------------------
# Mojibake signatures: UTF-8 bytes decoded as latin-1/cp1252 somewhere upstream.
# 'Ã©' is U+00E9 mangled, 'â€™' is a curly apostrophe mangled, 'ï»¿' is a BOM
# that survived as text, 'Â ' is a non-breaking space mangled.
MOJIBAKE = re.compile(r"Ã[\x80-\xbf]|â€[\x9c\x9d\x99\x93\x94]|ï»¿|Â[\xa0\xb7]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(\s[^<>]*)?/?>")
HTML_ENTITY = re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d+|#x[0-9a-fA-F]+);")
MD_LINK = re.compile(r"\[[^\]]{1,80}\]\([^)]{1,200}\)")
MD_HEADING = re.compile(r"^#{1,6}\s", re.MULTILINE)
CODE_FENCE = re.compile(r"```|^\s{4,}\S.*[;{}]\s*$", re.MULTILINE)
URL = re.compile(r"https?://\S+")
WORD = re.compile(r"[A-Za-z']+")
REPEAT_RUN = re.compile(r"(.)\1{9,}")

# Short, frequent, navigation-shaped lines. Presence is a signal, not a verdict.
BOILERPLATE_HINTS = re.compile(
    r"cookie|privacy policy|terms of (use|service)|all rights reserved|sign in|"
    r"subscribe|newsletter|skip to (main )?content|read more|share this|"
    r"copyright|©\s*\d{4}|javascript is|enable javascript",
    re.IGNORECASE,
)

# Frequency-ordered English function words. Their rate in a document separates
# English prose from other languages, from code, and from keyword spam far more
# cheaply than a language-ID model, and with no extra dependency.
EN_STOPWORDS = frozenset(
    "the of and to a in that is was it for as with his he be on i by not this "
    "are or from at have an they which one you were her all she there would "
    "their we him been has when who will more no if out so said what up its "
    "about into them can only other new some could time these two may then do "
    "first any my now such like our over man me even most made after also did "
    "many before must through back years where much your way well down should "
    "because each just those people mr how too little state good very make "
    "world still own see men work long get here between both life being under "
    "never day same another know while last might us great old year off come "
    "since against go came right used take three".split()
)

TERMINAL_PUNCT = tuple(".!?\"')]}”’")


# --- document sources ------------------------------------------------------
def iter_jsonl(path: Path, text_field: str) -> Iterator[dict]:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if text_field in rec:
                yield rec


def iter_parquet(path: Path, text_field: str) -> Iterator[dict]:
    import pyarrow.parquet as pq

    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"no .parquet files under {path}")
    for f in files:
        pf = pq.ParquetFile(f)
        # Row-group streaming keeps peak memory near one row group (~100MB),
        # not the whole ~2GB shard.
        for batch in pf.iter_batches(batch_size=2048):
            for rec in batch.to_pylist():
                if text_field in rec:
                    yield rec


def iter_documents(path: Path, text_field: str, limit: int | None) -> Iterator[dict]:
    src = iter_parquet(path, text_field) if (path.is_dir() or path.suffix == ".parquet") else iter_jsonl(path, text_field)
    for i, rec in enumerate(src):
        if limit is not None and i >= limit:
            return
        yield rec


# --- analysis --------------------------------------------------------------
def stable_hash(tokens: list[str]) -> int:
    """Deterministic 64-bit n-gram fingerprint.

    Python's builtin hash() is salted per process (PYTHONHASHSEED), so using it
    would make the near-duplicate measurement irreproducible across runs -- fatal
    in a project whose claims rest on reproducibility.
    """
    return int.from_bytes(
        hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8).digest(), "big"
    )


def normalize_for_dupes(text: str) -> str:
    """Lowercase, collapse whitespace, drop punctuation -- the normalization the
    paper's overlap analysis uses, so Phase 1 and Phase 17 agree on 'same text'."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def analyze(docs: Iterator[dict], text_field: str, ngram_n: int, ngram_docs: int) -> dict:
    n_docs = 0
    total_chars = 0
    doc_chars: list[int] = []
    doc_words: list[int] = []
    line_lens: list[int] = []

    doc_hashes: Counter[str] = Counter()
    line_counts: Counter[str] = Counter()

    counts = Counter()          # documents in which a failure mode appears
    occurrences = Counter()     # raw occurrence counts, for rate reporting
    meta_lang: Counter[str] = Counter()
    lang_scores: list[float] = []
    edu_scores: list[float] = []
    stopword_ratios: list[float] = []
    nonascii_ratios: list[float] = []

    seen_ngrams: set[int] = set()
    ngram_overlap: list[float] = []

    flagged: dict[str, list[tuple[int, str]]] = {k: [] for k in (
        "mojibake", "replacement_char", "control_chars", "html", "markdown",
        "code", "boilerplate", "very_short", "digit_heavy", "shouting",
        "repeat_run", "truncated", "low_stopword",
    )}

    def keep_example(kind: str, idx: int, text: str) -> None:
        if len(flagged[kind]) < 5:
            flagged[kind].append((idx, text[:400]))

    for idx, rec in enumerate(docs):
        text = rec[text_field]
        if not isinstance(text, str):
            continue
        n_docs += 1
        total_chars += len(text)

        lines = text.split("\n")
        words = WORD.findall(text)
        doc_chars.append(len(text))
        doc_words.append(len(words))
        line_lens.extend(len(ln) for ln in lines)

        # --- duplicates
        norm = normalize_for_dupes(text)
        doc_hashes[hashlib.blake2b(norm.encode("utf-8"), digest_size=16).hexdigest()] += 1
        for ln in lines:
            s = ln.strip()
            if len(s) >= 20:
                line_counts[s] += 1

        # --- near-duplicates: fraction of this document's word n-grams already
        # seen in an earlier document. Measured, not thresholded -- Phase 1.5
        # picks the fuzzy threshold *after* seeing this distribution.
        if idx < ngram_docs and len(words) >= ngram_n:
            toks = norm.split()
            grams = {stable_hash(toks[i:i + ngram_n]) for i in range(len(toks) - ngram_n + 1)}
            if grams:
                ngram_overlap.append(len(grams & seen_ngrams) / len(grams))
                seen_ngrams |= grams

        # --- encoding
        if MOJIBAKE.search(text):
            counts["mojibake"] += 1
            occurrences["mojibake"] += len(MOJIBAKE.findall(text))
            keep_example("mojibake", idx, text)
        if "�" in text:
            counts["replacement_char"] += 1
            occurrences["replacement_char"] += text.count("�")
            keep_example("replacement_char", idx, text)
        if CONTROL.search(text):
            counts["control_chars"] += 1
            keep_example("control_chars", idx, text)
        if unicodedata.normalize("NFC", text) != text:
            counts["not_nfc"] += 1

        # --- markup
        if HTML_TAG.search(text) or HTML_ENTITY.search(text):
            counts["html"] += 1
            occurrences["html"] += len(HTML_TAG.findall(text)) + len(HTML_ENTITY.findall(text))
            keep_example("html", idx, text)
        if MD_LINK.search(text) or MD_HEADING.search(text):
            counts["markdown"] += 1
            keep_example("markdown", idx, text)
        if CODE_FENCE.search(text):
            counts["code"] += 1
            keep_example("code", idx, text)
        n_urls = len(URL.findall(text))
        occurrences["urls"] += n_urls
        if n_urls > 0:
            counts["has_url"] += 1

        # --- boilerplate
        if BOILERPLATE_HINTS.search(text):
            counts["boilerplate"] += 1
            keep_example("boilerplate", idx, text)

        # --- language
        if words:
            sw = sum(1 for w in words if w.lower() in EN_STOPWORDS) / len(words)
            stopword_ratios.append(sw)
            if sw < 0.10:
                counts["low_stopword"] += 1
                keep_example("low_stopword", idx, text)
        nonascii = sum(1 for c in text if ord(c) > 127)
        nonascii_ratios.append(nonascii / len(text) if text else 0.0)
        if rec.get("language"):
            meta_lang[rec["language"]] += 1
        if isinstance(rec.get("language_score"), (int, float)):
            lang_scores.append(float(rec["language_score"]))
        if isinstance(rec.get("score"), (int, float)):
            edu_scores.append(float(rec["score"]))

        # --- quality
        if len(text) < 200:
            counts["very_short"] += 1
            keep_example("very_short", idx, text)
        digits = sum(c.isdigit() for c in text)
        letters = sum(c.isalpha() for c in text)
        if letters and digits / max(len(text), 1) > 0.20:
            counts["digit_heavy"] += 1
            keep_example("digit_heavy", idx, text)
        uppers = sum(c.isupper() for c in text)
        if letters > 100 and uppers / letters > 0.30:
            counts["shouting"] += 1
            keep_example("shouting", idx, text)
        if REPEAT_RUN.search(text):
            counts["repeat_run"] += 1
            keep_example("repeat_run", idx, text)
        stripped = text.rstrip()
        if stripped and not stripped.endswith(TERMINAL_PUNCT):
            counts["truncated"] += 1
            keep_example("truncated", idx, text)

    if n_docs == 0:
        raise SystemExit("no documents read -- check --path and --text-field")

    exact_dupe_docs = sum(c - 1 for c in doc_hashes.values() if c > 1)
    repeated_lines = [(ln, c) for ln, c in line_counts.most_common(40) if c > 1]

    return {
        "n_docs": n_docs,
        "total_chars": total_chars,
        "doc_chars": doc_chars,
        "doc_words": doc_words,
        "line_lens": line_lens,
        "counts": counts,
        "occurrences": occurrences,
        "unique_docs": len(doc_hashes),
        "exact_dupe_docs": exact_dupe_docs,
        "repeated_lines": repeated_lines,
        "meta_lang": meta_lang,
        "lang_scores": lang_scores,
        "edu_scores": edu_scores,
        "stopword_ratios": stopword_ratios,
        "nonascii_ratios": nonascii_ratios,
        "ngram_overlap": ngram_overlap,
        "ngram_n": ngram_n,
        "flagged": flagged,
    }


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[k])


def dist_row(label: str, values: list[int | float], fmt: str = ",.0f") -> str:
    if not values:
        return f"| {label} | - | - | - | - | - | - |"
    return (
        f"| {label} | {min(values):{fmt}} | {pct(values,0.25):{fmt}} | "
        f"{statistics.median(values):{fmt}} | {pct(values,0.75):{fmt}} | "
        f"{pct(values,0.99):{fmt}} | {max(values):{fmt}} |"
    )


def render_report(a: dict, *, name: str, path: Path, limit: int | None, manifest: dict | None) -> str:
    n = a["n_docs"]
    c = a["counts"]

    def rate(key: str) -> str:
        return f"{c[key]:,} ({100 * c[key] / n:.2f}%)"

    lines: list[str] = []
    w = lines.append

    w(f"# Phase 1 — Become One With the Data: {name}")
    w("")
    w(f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `src/inspect_data.py`.")
    w("")
    w("## Corpus provenance")
    w("")
    w("| Field | Value |")
    w("|---|---|")
    w(f"| Name | {name} |")
    w(f"| Path | `{path}` |")
    w(f"| Documents read | {n:,}{' (capped by --limit)' if limit and n >= limit else ''} |")
    w(f"| Raw characters | {a['total_chars']:,} |")
    if manifest:
        w(f"| Source repo | `{manifest.get('repo_id', '?')}` |")
        w(f"| License | {manifest.get('license', '?')} |")
        w(f"| Downloaded (UTC) | {manifest.get('downloaded_utc', '?')} |")
        w(f"| Substitute for | {manifest.get('substitute_for', '?')} |")
        for f in manifest.get("files", []):
            w(f"| Shard `{f['local_path']}` | {f['bytes']:,} bytes, sha256 `{f['sha256'][:32]}…` |")
    w("")

    w("## Length distributions")
    w("")
    w("| Unit | min | p25 | median | p75 | p99 | max |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    w(dist_row("Characters per document", a["doc_chars"]))
    w(dist_row("Words per document", a["doc_words"]))
    w(dist_row("Characters per line", a["line_lens"]))
    w("")

    w("## Phase 1 checks")
    w("")
    w("| Check | Finding |")
    w("|---|---|")
    w(f"| Encoding — mojibake | {rate('mojibake')} of documents; {a['occurrences']['mojibake']:,} occurrences |")
    w(f"| Encoding — U+FFFD replacement char | {rate('replacement_char')} |")
    w(f"| Encoding — control characters | {rate('control_chars')} |")
    w(f"| Encoding — not NFC-normalized | {rate('not_nfc')} |")
    w(f"| Markup — HTML tags/entities | {rate('html')} |")
    w(f"| Markup — Markdown links/headings | {rate('markdown')} |")
    w(f"| Markup — code-shaped text | {rate('code')} |")
    w(f"| Markup — contains a URL | {rate('has_url')}; {a['occurrences']['urls']:,} URLs total |")
    w(f"| Boilerplate — nav/cookie/legal phrases | {rate('boilerplate')} |")
    w(f"| Duplicates — exact documents | {a['unique_docs']:,} unique of {n:,}; {a['exact_dupe_docs']:,} redundant copies |")
    w(f"| Duplicates — repeated lines (≥20 chars, ≥2×) | {len(a['repeated_lines'])} in top-40 |")
    w(f"| Language — English stopword ratio | median {statistics.median(a['stopword_ratios']):.3f} (p01 {pct(a['stopword_ratios'],0.01):.3f}) |" if a["stopword_ratios"] else "| Language | no words found |")
    w(f"| Language — documents below 10% stopwords | {rate('low_stopword')} |")
    w(f"| Language — non-ASCII character ratio | median {statistics.median(a['nonascii_ratios']):.4f}, p99 {pct(a['nonascii_ratios'],0.99):.4f} |")
    w(f"| Quality — very short (<200 chars) | {rate('very_short')} |")
    w(f"| Quality — digit-heavy (>20% digits) | {rate('digit_heavy')} |")
    w(f"| Quality — shouting (>30% uppercase) | {rate('shouting')} |")
    w(f"| Quality — 10+ repeated-character runs | {rate('repeat_run')} |")
    w(f"| Quality — no terminal punctuation (truncation) | {rate('truncated')} |")
    w("")

    if a["meta_lang"]:
        w("### Corpus-provided language metadata")
        w("")
        w("| Language | Documents |")
        w("|---|---:|")
        for lang, cnt in a["meta_lang"].most_common(10):
            w(f"| {lang} | {cnt:,} |")
        if a["lang_scores"]:
            w("")
            w(f"Language-ID confidence: median {statistics.median(a['lang_scores']):.3f}, "
              f"p01 {pct(a['lang_scores'], 0.01):.3f}, min {min(a['lang_scores']):.3f}.")
        w("")

    if a["edu_scores"]:
        w("### Corpus-provided educational-value score")
        w("")
        w(f"median {statistics.median(a['edu_scores']):.2f}, p01 {pct(a['edu_scores'],0.01):.2f}, "
          f"p99 {pct(a['edu_scores'],0.99):.2f}, min {min(a['edu_scores']):.2f}, max {max(a['edu_scores']):.2f}.")
        w("")
        w("This is the filter that stands in for WebText's Reddit-karma signal. It is a "
          "*different mechanism*, so the retained document mix is not WebText's.")
        w("")

    ov = a["ngram_overlap"]
    w(f"## Near-duplicate probe (word {a['ngram_n']}-grams)")
    w("")
    if ov:
        share_any = sum(1 for v in ov if v > 0) / len(ov)
        heavy = sum(1 for v in ov if v > 0.5) / len(ov)
        w(f"Over the first {len(ov):,} documents, fraction of each document's word "
          f"{a['ngram_n']}-grams already seen in an earlier document:")
        w("")
        w(f"- median {statistics.median(ov):.4f}, p75 {pct(ov,0.75):.4f}, p95 {pct(ov,0.95):.4f}, p99 {pct(ov,0.99):.4f}, max {max(ov):.4f}")
        w(f"- {100 * share_any:.2f}% of documents share at least one {a['ngram_n']}-gram with an earlier document")
        w(f"- {100 * heavy:.2f}% of documents overlap an earlier document by more than half their {a['ngram_n']}-grams")
        w("")
        w("This is a **measurement**, not a threshold. Phase 1.5 chooses the fuzzy "
          "deduplication cutoff from this distribution; the same normalized-8-gram "
          "machinery is reused in Phase 17 for evaluation-set contamination.")
    else:
        w("Not enough documents to measure.")
    w("")

    if a["repeated_lines"]:
        w("## Most repeated lines")
        w("")
        w("| Count | Line |")
        w("|---:|---|")
        for ln, cnt in a["repeated_lines"][:25]:
            safe = ln.replace("|", "\\|")[:160]
            w(f"| {cnt:,} | `{safe}` |")
        w("")

    w("## Observed failure modes (examples)")
    w("")
    any_example = False
    for kind, examples in a["flagged"].items():
        if not examples:
            continue
        any_example = True
        w(f"### {kind} ({c[kind]:,} documents)")
        w("")
        for idx, snippet in examples[:3]:
            w(f"- doc #{idx}: `{snippet.replace(chr(10), ' ⏎ ').replace('`', '´')[:300]}`")
        w("")
    if not any_example:
        w("No flagged examples.")
        w("")

    w("## Manual inspection")
    w("")
    w("Automated counts locate suspicion; they do not replace reading. See the "
      "companion dump next to this report and record, by hand, whether the sampled "
      "documents read as whole documents or as scraped fragments.")
    w("")
    return "\n".join(lines) + "\n"


def write_manual_sample(path: Path, text_field: str, out: Path, n: int, limit: int | None) -> int:
    """Dump every k-th document so the sample spans the corpus deterministically."""
    docs = list(iter_documents(path, text_field, limit))
    if not docs:
        return 0
    step = max(1, len(docs) // n)
    picked = docs[::step][:n]
    with out.open("w", encoding="utf-8") as fh:
        fh.write(f"# Manual inspection sample: {n} documents, every {step}th of {len(docs)}\n")
        fh.write(f"# source: {path}\n\n")
        for i, rec in enumerate(picked):
            fh.write(f"{'=' * 78}\n[{i}] doc index {i * step}")
            for meta in ("url", "language", "language_score", "score", "token_count", "dump"):
                if meta in rec:
                    fh.write(f" | {meta}={rec[meta]}")
            fh.write(f"\n{'=' * 78}\n{rec[text_field]}\n\n")
    return len(picked)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", required=True, help="parquet file/dir, or {'text': ...} JSONL")
    ap.add_argument("--name", default=None, help="corpus name for the report")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--limit", type=int, default=None, help="max documents to read")
    ap.add_argument("--sample-docs", type=int, default=250, help="documents in the manual dump (README asks for 200+)")
    ap.add_argument("--ngram-n", type=int, default=8, help="n for the near-duplicate probe")
    ap.add_argument("--ngram-docs", type=int, default=5000, help="documents in the near-duplicate probe")
    ap.add_argument("--report-suffix", default=None, help="suffix for reports/phase_01_data_report<suffix>.md")
    args = ap.parse_args()

    path = Path(args.path)
    if not path.exists():
        raise SystemExit(f"path does not exist: {path}")
    name = args.name or path.name

    manifest = None
    mf = (path if path.is_dir() else path.parent) / "manifest.json"
    if mf.exists():
        manifest = json.loads(mf.read_text())

    print(f"[inspect] reading {path} ...", file=sys.stderr)
    analysis = analyze(
        iter_documents(path, args.text_field, args.limit),
        args.text_field,
        args.ngram_n,
        args.ngram_docs,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.report_suffix}" if args.report_suffix else ""
    report_path = REPORTS_DIR / f"phase_01_data_report{suffix}.md"
    sample_path = REPORTS_DIR / f"phase_01_manual_sample{suffix}.txt"

    report_path.write_text(render_report(analysis, name=name, path=path, limit=args.limit, manifest=manifest))
    n_sampled = write_manual_sample(path, args.text_field, sample_path, args.sample_docs, args.limit)

    print(f"[inspect] {analysis['n_docs']:,} documents analyzed", file=sys.stderr)
    print(f"[inspect] report -> {report_path}", file=sys.stderr)
    print(f"[inspect] {n_sampled} documents for manual reading -> {sample_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
