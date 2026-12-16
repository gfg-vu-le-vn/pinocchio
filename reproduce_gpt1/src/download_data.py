"""One-shot heavy-data download for the GPT-1 reproduction project.

Downloads BookCorpus (the paper's actual pretraining corpus -- community
reconstruction, the original bookcorpus.com went offline years ago) and
WikiText-103-raw (fallback/alternative pretrain corpus, already used for the
Loop 1 skeleton), plus all 8 GLUE task datasets (RTE, MRPC, STS-B, CoLA,
SST-2, QNLI, QQP, MNLI).

Hugging Face Hub file downloads (huggingface.co/.../resolve/...) are blocked
in this environment by a corporate Zscaler proxy -- every HF file resolves
through the us.aws.cdn.hf.co Xet-bridge CDN, which returns 403. So this uses
the original classic mirrors instead, which are reachable:
  - GLUE: dl.fbaipublicfiles.com/glue/data/*.zip (the standard glue baselines
    download mirror)
  - WikiText-103-raw: wikitext.smerity.com (the dataset author's own mirror;
    the original s3.amazonaws.com/research.metamind.io bucket is dead/403)
  - BookCorpus: storage.googleapis.com/huggingface-nlp/... (the archive HF's
    own bookcorpus.py loading script downloads from internally -- GCS isn't
    behind the blocked CDN, only huggingface.co's own file resolver is)

Zips/archives are cached under data/raw_zips/ on the HDD, extracted, and
normalized into JSONL under data/raw/ for manual inspection in Phase 1 /
Phase 1.5.
"""

from __future__ import annotations

import csv
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
ZIP_CACHE = DATA_ROOT / "raw_zips"
RAW_DIR = DATA_ROOT / "raw"

WIKITEXT103_URL = "https://wikitext.smerity.com/wikitext-103-raw-v1.zip"
WIKITEXT2_URL = "https://wikitext.smerity.com/wikitext-2-raw-v1.zip"
BOOKCORPUS_URL = "https://storage.googleapis.com/huggingface-nlp/datasets/bookcorpus/bookcorpus.tar.bz2"

GLUE_URLS = {
    "cola": "https://dl.fbaipublicfiles.com/glue/data/CoLA.zip",
    "sst2": "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip",
    "stsb": "https://dl.fbaipublicfiles.com/glue/data/STS-B.zip",
    "qqp": "https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip",
    "mnli": "https://dl.fbaipublicfiles.com/glue/data/MNLI.zip",
    "qnli": "https://dl.fbaipublicfiles.com/glue/data/QNLIv2.zip",
    "rte": "https://dl.fbaipublicfiles.com/glue/data/RTE.zip",
}
# MRPC has no direct per-task zip (licensing) -- reconstruct train/validation/test
# the same way the original glue baselines download_glue.py script does: pull the
# raw MSR paraphrase train/test dumps plus the official dev-set id list, then split.
MRPC_TRAIN_URL = "https://dl.fbaipublicfiles.com/senteval/senteval_data/msr_paraphrase_train.txt"
MRPC_TEST_URL = "https://dl.fbaipublicfiles.com/senteval/senteval_data/msr_paraphrase_test.txt"
MRPC_DEV_IDS_URL = "https://dl.fbaipublicfiles.com/glue/data/mrpc_dev_ids.tsv"


def download(url: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    subprocess.run(["curl", "-sSL", "-f", "-o", str(out_path), url], check=True)
    return out_path


def extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return dest


def _download_wikitext(url: str, zip_name: str, extract_dirname: str, out_prefix: str) -> None:
    zip_path = download(url, ZIP_CACHE / zip_name)
    extracted = extract_zip(zip_path, ZIP_CACHE / extract_dirname)
    src_dir = next(extracted.glob(extract_dirname.replace("-v1", "")), extracted)
    for split, fname in [
        ("train", "wiki.train.raw"),
        ("validation", "wiki.valid.raw"),
        ("test", "wiki.test.raw"),
    ]:
        src = src_dir / fname
        out = RAW_DIR / "pretrain" / f"{out_prefix}_{split}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with src.open("r", encoding="utf-8", errors="replace") as fin, out.open("w", encoding="utf-8") as fout:
            for line in fin:
                if line.strip():
                    fout.write(json.dumps({"text": line.rstrip("\n")}, ensure_ascii=False) + "\n")
                    n += 1
        print(f"  {split}: {n:,} lines -> {out}")


def download_wikitext2_corpus() -> None:
    print("=== WikiText-2-raw (pretrain corpus, tiny-tier / pipeline smoke test) ===")
    _download_wikitext(WIKITEXT2_URL, "wikitext-2-raw-v1.zip", "wikitext-2-raw-v1", "wikitext2")


def download_wikitext103_corpus() -> None:
    print("=== WikiText-103-raw (pretrain corpus, fallback/alternative) ===")
    _download_wikitext(WIKITEXT103_URL, "wikitext-103-raw-v1.zip", "wikitext-103-raw-v1", "wikitext103")


def download_bookcorpus() -> None:
    print("=== BookCorpus (pretrain corpus, paper-faithful) ===")
    archive_path = download(BOOKCORPUS_URL, ZIP_CACHE / "bookcorpus.tar.bz2")
    out = RAW_DIR / "pretrain" / "bookcorpus_train.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(archive_path, "r:bz2") as tar, out.open("w", encoding="utf-8") as fout:
        for member in tar:
            if not member.isfile():
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            for line in f:
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    n += 1
            if n % 1_000_000 < 200:
                print(f"  ...{n:,} lines so far")
    print(f"  train: {n:,} lines -> {out}")


def tsv_to_jsonl(tsv_path: Path, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with tsv_path.open("r", encoding="utf-8", errors="replace", newline="") as f, out_path.open(
        "w", encoding="utf-8"
    ) as out:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def find_task_files(task_dir: Path) -> dict[str, Path]:
    """Map train/dev/test(_matched/_mismatched) tsv files to split names.

    Skips the MNLI-style 'original/' subfolder (duplicate jsonl/txt source
    dumps, not tsv, so rglob("*.tsv") already excludes it by extension).
    """
    files = {}
    for p in task_dir.rglob("*.tsv"):
        name = p.stem.lower()
        if name.startswith("dev"):
            name = "validation" + name[len("dev") :]
        if name.split("_")[0] in ("train", "validation", "test"):
            files[name] = p
    return files


# CoLA's train.tsv/dev.tsv ship with NO header row (source, label,
# original-annotator-notes, sentence) -- unlike every other GLUE task's tsvs,
# and unlike CoLA's own test.tsv, which does have a header ("index",
# "sentence"). Feeding train/dev through the generic csv.DictReader path
# silently corrupts them: it treats the first real training example as the
# column names, discarding it and mislabeling every other row's fields.
COLA_COLUMNS = ["source", "label", "original_annotator_notes", "sentence"]


def cola_tsv_to_jsonl(tsv_path: Path, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with tsv_path.open("r", encoding="utf-8", errors="replace", newline="") as f, out_path.open(
        "w", encoding="utf-8"
    ) as out:
        reader = csv.DictReader(f, fieldnames=COLA_COLUMNS, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def download_glue() -> None:
    for task, url in GLUE_URLS.items():
        print(f"=== GLUE: {task} ===")
        zip_path = download(url, ZIP_CACHE / f"{task}.zip")
        extracted = extract_zip(zip_path, ZIP_CACHE / task)
        task_root = next((p for p in extracted.iterdir() if p.is_dir()), extracted)
        for split, path in find_task_files(task_root).items():
            out = RAW_DIR / "glue" / task / f"{split}.jsonl"
            if task == "cola" and split in ("train", "validation"):
                n = cola_tsv_to_jsonl(path, out)
            else:
                n = tsv_to_jsonl(path, out)
            print(f"  {split}: {n:,} rows -> {out}")

    print("=== GLUE: mrpc ===")
    download_mrpc()


def download_mrpc() -> None:
    train_raw = download(MRPC_TRAIN_URL, ZIP_CACHE / "mrpc" / "msr_paraphrase_train.txt")
    test_raw = download(MRPC_TEST_URL, ZIP_CACHE / "mrpc" / "msr_paraphrase_test.txt")
    dev_ids_raw = download(MRPC_DEV_IDS_URL, ZIP_CACHE / "mrpc" / "mrpc_dev_ids.tsv")

    dev_ids = set()
    with dev_ids_raw.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                dev_ids.add(tuple(parts))

    out_dir = RAW_DIR / "glue" / "mrpc"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    with train_raw.open("r", encoding="utf-8", errors="replace") as fin, (
        out_dir / "train.jsonl"
    ).open("w", encoding="utf-8") as train_out, (out_dir / "validation.jsonl").open(
        "w", encoding="utf-8"
    ) as dev_out:
        next(fin)  # header
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                continue
            label, id1, id2, s1, s2 = parts
            row = {"label": label, "idx1": id1, "idx2": id2, "sentence1": s1, "sentence2": s2}
            if (id1, id2) in dev_ids:
                dev_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["validation"] += 1
            else:
                train_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["train"] += 1

    n_test = 0
    with test_raw.open("r", encoding="utf-8", errors="replace") as fin, (
        out_dir / "test.jsonl"
    ).open("w", encoding="utf-8") as test_out:
        next(fin)  # header
        for idx, line in enumerate(fin):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                continue
            _label, id1, id2, s1, s2 = parts
            row = {"index": idx, "idx1": id1, "idx2": id2, "sentence1": s1, "sentence2": s2}
            test_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_test += 1

    print(f"  train: {counts['train']:,} rows -> {out_dir / 'train.jsonl'}")
    print(f"  validation: {counts['validation']:,} rows -> {out_dir / 'validation.jsonl'}")
    print(f"  test: {n_test:,} rows -> {out_dir / 'test.jsonl'}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_bookcorpus()
    download_wikitext2_corpus()
    download_wikitext103_corpus()
    download_glue()
    print("Done.")


if __name__ == "__main__":
    main()
