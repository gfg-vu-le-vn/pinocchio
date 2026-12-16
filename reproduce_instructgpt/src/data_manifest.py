"""Inventory the InstructGPT milestone's data directory into data/manifest.json.

Every file under data/raw and data/models is hashed (sha256), sized and, where
the format allows, counted (records). The SOURCES table below records where
each dataset came from and how far its provenance was verified. Nothing here
downloads anything; downloads were done by hand because huggingface.co and
*.hf.co are TLS-intercepted on this network by a FortiGate CA
(CN=FGT90GTK25043243) that the machine does not trust. Every file came from
a non-HF host: GitHub (raw / LFS media), OpenAI's Azure blob bucket, or Kaggle.

Usage:
    python -m reproduce_instructgpt.src.data_manifest          # write manifest.json
    python -m reproduce_instructgpt.src.data_manifest --print  # also print a summary
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
MANIFEST = DATA_ROOT / "manifest.json"

NETWORK_NOTE = (
    "On 2026-09-24 huggingface.co and *.hf.co were TLS-intercepted by a FortiGate CA "
    "(CN=FGT90GTK25043243) that this machine does not trust, so the first copies came "
    "from GitHub, OpenAI's Azure bucket and Kaggle. On 2026-09-25 the network path changed "
    "to Zscaler (whose root is installed) and HF became reachable; canonical copies were "
    "then fetched into *hf_canonical* / *_hf* folders and used to verify the earlier ones."
)

# Provenance, keyed by the first path component under raw/ (or models/).
SOURCES: dict[str, dict] = {
    "raw/dolly": {
        "name": "databricks-dolly-15k",
        "role": "SFT demonstrations. Human-written by Databricks employees in "
                "InstructGPT's use-case categories. Paper analogue: 12,725 "
                "labeler-written demonstrations.",
        "canonical": "https://huggingface.co/datasets/databricks/databricks-dolly-15k (CC BY-SA 3.0)",
        "copies": {
            "hf_canonical": "huggingface.co/datasets/databricks/databricks-dolly-15k, main. 15,011 records. "
                            "sha256 2df90833... equals the HF LFS record. PRIMARY.",
            "github_copy_jzweber_SLM": "third-party GitHub LFS copy. Byte-identical to hf_canonical "
                                       "(same sha256). Citation markers like [4] stripped from contexts, "
                                       "258 contexts blanked, 131 categories relabeled relative to the "
                                       "Kaggle copy: the later HF revision.",
            "kaggle_official_databricks": "kaggle.com/datasets/databricks/databricks-dolly-15k, uploaded "
                                          "by the databricks account, dated 2023-04-12. 15,015 records. "
                                          "The original release. Kept for the diff.",
        },
    },
    "raw/hh-rlhf": {
        "name": "Anthropic hh-rlhf",
        "role": "Human pairwise comparisons (chosen/rejected dialogues) for the "
                "off-policy RM comparison arm. red-team-attempts is transcripts "
                "with harmlessness ratings, not comparisons.",
        "canonical": "https://github.com/anthropics/hh-rlhf (MIT) == HF Anthropic/hh-rlhf",
        "copies": {".": "canonical GitHub repo: harmless-base and red-team via raw.githubusercontent.com "
                        "(committed in git), helpful-* via media.githubusercontent.com (git-lfs)."},
    },
    "raw/oasst1": {
        "name": "OpenAssistant oasst1",
        "role": "Human-written prompts and replies with human K-way rankings per "
                "prompt (rank column). Reproduces the paper's K-choose-2 "
                "per-prompt batching. Multilingual: filter lang == 'en'.",
        "canonical": "https://huggingface.co/datasets/OpenAssistant/oasst1 (Apache 2.0); "
                     "official splits 84,437 train / 4,401 validation messages",
        "copies": {"hf_canonical": "huggingface.co/datasets/OpenAssistant/oasst1: data/train and data/validation "
                                   "parquet plus the 2023-04-12_oasst_ready trees/messages jsonl.gz. PRIMARY.",
                   "kaggle_copy_snehilsanyal": "kaggle.com/datasets/snehilsanyal/oasst1, dated 2023-04-18. "
                                               "Row counts and columns match the HF release exactly; "
                                               "see manifest hashes for the byte comparison."},
    },
    "raw/openai_tldr": {
        "name": "OpenAI summarize-from-feedback (TL;DR)",
        "role": "The dataset behind Stiennon et al. 2020 and the N+ Implementation "
                "Details paper. tldr_3_filtered = SFT (post -> human TL;DR). "
                "comparisons = human pairwise comparisons of model summaries, "
                "on-policy for OpenAI's sup4/ppo policies. axis_evals = 1-7 "
                "Likert ratings on overall/accuracy/coverage/coherence. samples = "
                "OpenAI's own policy outputs. Single task, English, short "
                "responses (53 tokens): the cheapest full SFT->RM->PPO track.",
        "canonical": "https://openaipublic.blob.core.windows.net/summarize-from-feedback/ (canonical, "
                     "not intercepted). github.com/openai/summarize-from-feedback",
        "copies": {".": "canonical bucket. Not downloaded: datasets/tldr_3_filtered_queries (459 MB, the "
                        "same posts pre-formatted; tldr_dataset.py in the N+ repo regenerates it), "
                        "models/ (14 GB of TF checkpoints), website/."},
    },
    "raw/webgpt_comparisons": {
        "name": "OpenAI webgpt_comparisons",
        "role": "Human pairwise comparisons of long-form answers with quotes "
                "(ELI5/TriviaQA questions). Scores in {-1,-0.5,0,0.5,1}; 0 = tie.",
        "canonical": "https://huggingface.co/datasets/openai/webgpt_comparisons (19,578 rows)",
        "copies": {"hf_canonical_parquet": "huggingface.co/datasets/openai/webgpt_comparisons, branch "
                                           "refs/convert/parquet (the main branch holds only a loading "
                                           "script). 19,578 rows. PRIMARY.",
                   "kaggle_copy_thedevastator": "third-party Kaggle CSV copy, dated 2023-11-30. 19,578 rows, "
                                                "columns match HF."},
    },
    "raw/ultrafeedback_binarized": {
        "name": "HuggingFaceH4 ultrafeedback_binarized",
        "role": "GPT-4-judged preference pairs (NOT human). Splits train_sft / "
                "train_prefs / train_gen mirror the SFT / RM / PPO-prompt "
                "structure. Use as a large synthetic arm or as PPO prompts only.",
        "canonical": "https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized",
        "copies": {"hf_canonical": "huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized, main: the "
                                   "FIXED release with TruthfulQA-contaminated prompts removed (61,135 "
                                   "train rows). PRIMARY.",
                   "kaggle_copy_thedevastator": "third-party Kaggle CSV copy, dated 2023-11-23. 61,966 train "
                                                "rows: the ORIGINAL contaminated release. Keep only for the "
                                                "diff; do not evaluate on TruthfulQA with it."},
    },
    "raw/nplus_preprocessed": {
        "name": "N+ paper's preprocessed TL;DR datasets",
        "role": "The exact tokenized inputs of the N+ runs: *_tldr_3_filtered_oai_preprocessing_* is the "
                "SFT set (query/reference tokens, 512/562/53 caps, EOS appended), "
                "*_oai_preprocessing_* is the preference set (query_chosen/query_rejected tokens, "
                "169/638 caps) built from OpenAI's comparisons. Use to match their curves exactly; "
                "our own preprocessing of raw/openai_tldr must reproduce these.",
        "canonical": "huggingface.co/datasets/vwxyzjn/summarize_from_feedback_tldr_3_filtered_oai_preprocessing_1706381144 "
                     "and .../summarize_from_feedback_oai_preprocessing_1706381144",
        "copies": {".": "canonical HF repos, parquet."},
    },
    "models/pythia-160m-deduped_hf": {
        "name": "EleutherAI/pythia-160m-deduped",
        "role": "Smoke-test policy; the N+ repo's default base_model.",
        "canonical": "huggingface.co/EleutherAI/pythia-160m-deduped (Apache 2.0)",
        "copies": {".": "canonical HF repo, safetensors only (.bin excluded); sha256 verified against the HF LFS record."},
    },
    "models/pythia-410m-deduped_hf": {
        "name": "EleutherAI/pythia-410m-deduped",
        "role": "Track T policy that fits 11 GB in full.",
        "canonical": "huggingface.co/EleutherAI/pythia-410m-deduped (Apache 2.0)",
        "copies": {".": "canonical HF repo, safetensors only; sha256 verified against the HF LFS record."},
    },
    "models/pythia-1b-deduped_hf": {
        "name": "EleutherAI/pythia-1b-deduped",
        "role": "Track T policy matching the N+ paper's smallest published point; needs LoRA or 8-bit Adam here.",
        "canonical": "huggingface.co/EleutherAI/pythia-1b-deduped (Apache 2.0)",
        "copies": {".": "canonical HF repo, safetensors only (.bin excluded); sha256 fdb3f09a... verified "
                        "against the HF LFS record. The hf CLI stalled twice on this 2 GB file behind the proxy; "
                        "it was finished with a byte-range curl loop (see session notes in README section 4)."},
    },
    "models/SmolLM2-360M_hf": {
        "name": "HuggingFaceTB/SmolLM2-360M (base)",
        "role": "Track G policy candidate; the base model the Kaggle 'SmolLM2-360M' turned out not to be.",
        "canonical": "huggingface.co/HuggingFaceTB/SmolLM2-360M (Apache 2.0)",
        "copies": {".": "canonical HF repo; sha256 7aaff666... verified against the HF LFS record."},
    },
    "models/SmolLM-135M_hf": {
        "name": "HuggingFaceTB/SmolLM-135M (v1 base, FP32)",
        "role": "Requested small base policy (SmolLM v1, 600B-token pretraining, predecessor of SmolLM2). "
                "Same tokenizer family as SmolLM2. Track G candidate; also the smallest model on disk with "
                "a chat-free tokenizer for smoke tests.",
        "canonical": "huggingface.co/HuggingFaceTB/SmolLM-135M (Apache 2.0)",
        "copies": {".": "canonical HF repo, onnx/ excluded; sha256 verified against the HF LFS record."},
    },
    "models/SmolLM-360M_hf": {
        "name": "HuggingFaceTB/SmolLM-360M (v1 base, FP32)",
        "role": "Requested base policy at the size the original plan named. Track G candidate.",
        "canonical": "huggingface.co/HuggingFaceTB/SmolLM-360M (Apache 2.0)",
        "copies": {".": "canonical HF repo, onnx/ excluded; sha256 verified against the HF LFS record."},
    },
    "models/SmolLM-135M-Instruct_hf": {
        "name": "HuggingFaceTB/SmolLM-135M-Instruct (v1, SFT on synthetic instruction data)",
        "role": "Comparison policy only: what HF's own SFT recipe produced from SmolLM-135M. Never a "
                "starting point for our SFT. Use as a baseline in blind pairwise evaluation and as a "
                "reference for how far Track G moves from the base.",
        "canonical": "huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct (Apache 2.0)",
        "copies": {".": "canonical HF repo, onnx/ excluded; sha256 verified against the HF LFS record."},
    },
    "models/SmolLM-360M-Instruct_hf": {
        "name": "HuggingFaceTB/SmolLM-360M-Instruct (v1, SFT on synthetic instruction data)",
        "role": "Comparison policy only, paired with SmolLM-360M base. Same caveat as the 135M Instruct.",
        "canonical": "huggingface.co/HuggingFaceTB/SmolLM-360M-Instruct (Apache 2.0)",
        "copies": {".": "canonical HF repo, onnx/ excluded; sha256 verified against the HF LFS record."},
    },
    "models/SmolLM2-360M-Instruct_kaggle_pedromarcoslocatelli": {
        "name": "HuggingFaceTB SmolLM2-360M-Instruct (Kaggle Models copy, mislabeled 'SmolLM2-360M' there)",
        "role": "NOT the base model. It is the SFT+DPO Instruct checkpoint: chat template in "
                "tokenizer_config, DPO trainer_state (954 steps, 61,134 UltraFeedback samples), README "
                "names SmolLM2-360M-Instruct. Usable only as a comparison policy (what HF's own "
                "SFT->DPO recipe produced) or as a strong-ish baseline to beat; the milestone's SFT "
                "must start from a base model.",
        "canonical": "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct (Apache 2.0)",
        "copies": {".": "kaggle.com/models/pedromarcoslocatelli/smollm2-360m, transformers/default/1. "
                        "Bundled .cache/huggingface/download/*.metadata records HF commit "
                        "a10cc1512eabd3dde888204e902eca88bddb4951 and an etag for model.safetensors "
                        "equal to the local sha256, so the weights are byte-identical to what "
                        "huggingface_hub fetched from that commit. 361,821,120 BF16 params, config "
                        "matches SmolLM2-360M (hidden 960, 32 layers, 15 heads, 5 KV heads, vocab 49152)."},
    },
}

BLOCKED = {
    "smollm-corpus (PPO-ptx pretraining mix for SmolLM2)": "reachable now but hundreds of GB; not fetched. "
        "The GPT-2 milestone's OpenWebText shards serve as the ptx proxy for every policy.",
    "N+ released checkpoints (vwxyzjn/EleutherAI_pythia-*__sft/reward/ppo__tldr)": "reachable, not fetched yet; "
        "worth pulling the 1B SFT and RM to validate our evaluation code against theirs.",
}

SKIP_SUFFIXES = (".zip", ".tar.gz", ".metadata", ".gitignore", ".gitattributes", ".txt")


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_records(path: Path) -> int | None:
    name = path.name
    try:
        if name.endswith(".jsonl.gz"):
            with gzip.open(path, "rb") as fh:
                first = fh.read(1)
                if first == b"[":  # red_team_attempts is one JSON array
                    fh.seek(0)
                    return len(json.load(fh))
                fh.seek(0)
                return sum(1 for _ in fh)
        if name.endswith((".jsonl", ".json")):
            with path.open("rb") as fh:
                return sum(1 for line in fh if line.strip())
        if name.endswith(".parquet"):
            import pyarrow.parquet as pq
            return pq.read_metadata(path).num_rows
        if name.endswith(".csv"):
            csv.field_size_limit(sys.maxsize)
            with path.open(newline="", encoding="utf-8") as fh:
                return sum(1 for _ in csv.reader(fh)) - 1
    except Exception as exc:  # report, do not abort the inventory
        return f"count failed: {exc}"
    return None


def inventory() -> dict:
    files = {}
    for sub in ("raw", "models"):
        base = DATA_ROOT / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.name.endswith(SKIP_SUFFIXES) or "/.cache/" in str(p) or "/runs/" in str(p):
                continue
            rel = str(p.relative_to(DATA_ROOT))
            entry = {"bytes": p.stat().st_size, "sha256": sha256(p)}
            n = count_records(p)
            if n is not None:
                entry["records"] = n
            files[rel] = entry
    return {
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "network_note": NETWORK_NOTE,
        "sources": SOURCES,
        "blocked": BLOCKED,
        "files": files,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true", help="print a summary table")
    args = ap.parse_args()
    m = inventory()
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    if args.print:
        total = 0
        for rel, e in m["files"].items():
            total += e["bytes"]
            print(f"{rel:85s}{e['bytes']/1e6:9.1f} MB  {e.get('records', ''):>8}")
        print(f"{'TOTAL':85s}{total/1e6:9.1f} MB  ({len(m['files'])} files)")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
