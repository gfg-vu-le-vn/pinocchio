### Month 1 — Foundations, environment, baseline

- Read: TRL quickstart and reducing‑memory guides [1‑HF](https://huggingface.co/docs/trl/en/index). Skim QLoRA paper intro [3‑arXiv](https://arxiv.org/abs/2305.14314) and PEFT quicktour [2‑HF](https://huggingface.co/docs/peft/en/index).  
- Install stack: `pytorch`, `transformers`, `datasets`, `trl`, `peft`, `bitsandbytes`, `accelerate`, `unsloth`.  
- Pick a baseline instruct model you can fit comfortably:
  - Qwen2.5‑1.5B/3B‑Instruct [8‑Qwen](https://qwenlm.github.io/blog/qwen2.5/) or Phi‑3‑Mini‑Instruct [10‑HF](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct).  
- Run a quick inference sanity check and save a reference evaluation with LightEval or lm‑eval‑harness on GSM8K subset/BBH‑lite.

#### Why this month
- Establish a clean, reproducible GPU environment to avoid “it works on my machine” issues later.
- Lock in a small, reasoning‑leaning base model that fits 16 GB with 4‑bit loading.
- Capture a baseline so improvements from fine‑tuning are measurable.

#### What you’ll learn
- Install CUDA‑matched PyTorch, core HF tools, and 4‑bit (QLoRA) loading.
- Load/run a 1.5–3.8B instruct model in 4‑bit without OOM.
- Run LightEval/lm‑eval‑harness with fixed seeds and decoding.
- Log configs, metrics, and artifacts for reproducibility.

#### Checklist
- [ ] Choose base model (Qwen2.5-1.5B/3B or Phi-3 Mini) based on 16 GB VRAM headroom
- [ ] Create env (Python 3.10+, CUDA-matched PyTorch); set up conda/venv and pin versions
- [ ] Install core stack: transformers, datasets, trl, peft, bitsandbytes (CUDA), accelerate, unsloth, lighteval, lm-eval
- [ ] Verify GPU + 4-bit: load model with BitsAndBytes NF4, check bfloat16, log VRAM usage
- [ ] Run inference sanity check on 5 prompts with fixed decoding (temp/top_p/max_tokens)
- [ ] Run baseline eval (GSM8K/BBH/MMLU slices) with fixed seeds; save raw outputs
- [ ] Start experiment registry (YAML/CSV) with configs, package versions, and baseline metrics

#### Resources
- Hands‑on tutorials
  - [PyTorch install and CUDA selector (official)](https://pytorch.org/get-started/locally/)
  - [LightEval quickstart](https://huggingface.co/docs/lighteval/en/quickstart)
  - [lm‑evaluation‑harness quick tour + usage](https://github.com/EleutherAI/lm-evaluation-harness)
  - [vLLM quickstart (offline/serving)](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
- Papers
  - [Large Language Models: A Survey (2025)](https://arxiv.org/abs/2402.06196)
  - [Training Verifiers to Solve Math Word Problems (GSM8K)](https://arxiv.org/abs/2110.14168)
  - [Judging LLM‑as‑a‑Judge with MT‑Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
  - [A Comprehensive Overview of LLMs (2023)](https://arxiv.org/abs/2307.06435)
- Videos
  - [Install Hugging Face LightEval locally](https://www.youtube.com/watch?v=9SCQ0qnricM)
  - [Intro to LLM Evaluation w/ OpenAI Evals (walk‑through)](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [How to set up LLM evaluations (AWS Bedrock example)](https://www.youtube.com/watch?v=qgn4YX2SXk0)
  - [What is vLLM (IBM)](https://www.youtube.com/watch?v=McLdlg5Gc9s)


# Month 1 — Foundations, environment, and baseline

Goal: Stand up a clean, reproducible single‑GPU environment; load a 1.5–3.8B instruct model in 4‑bit; run sanity inference; produce a baseline evaluation snapshot you’ll reuse all year.

Below is a weekly plan with concrete commands, minimal scripts, success criteria, and common pitfalls. I also created a todo tracker for this month’s activities (scroll up to see it).

## Success criteria (end of Month 1)
- You can load a chosen 1.5–3.8B instruct model in 4‑bit NF4 on a 16 GB GPU and generate responses without OOM [1-PyTorch](https://pytorch.org/get-started/locally/), [2-TRL](https://huggingface.co/docs/trl/en/index), [3-PEFT](https://huggingface.co/docs/peft/en/index), [4-QLoRA](https://arxiv.org/abs/2305.14314).
- You can run a fixed‑seed sanity test on five prompts with reproducible decoding.
- You can run a baseline evaluation (GSM8K/BBH/MMLU slices) with LightEval or lm‑evaluation‑harness and save results to disk [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- You log environment metadata (hardware, CUDA, package versions), decoding policy, and baseline metrics in an experiment registry.

---

## Week 1 — System check + environment creation

Objectives
- Verify GPU, drivers, CUDA toolchain.
- Create an isolated Python environment.
- Install CUDA‑matched PyTorch using the official selector [1-PyTorch](https://pytorch.org/get-started/locally/).

Tasks
1. Verify GPU + driver + CUDA
   - Linux: 
     - `nvidia-smi` → confirm driver/CUDA runtime.
     - Note your GPU name and total VRAM (should be ≈16 GB).
   - Record this in your setup notes.

2. Create an isolated environment
   - Conda (recommended) or venv.
   - Keep environment name; example: `rl-month1`.

3. Install CUDA‑matched PyTorch
   - Use the official PyTorch selector to match your CUDA version [1-PyTorch](https://pytorch.org/get-started/locally/).

Commands
```bash
# Create environment (conda)
conda create -n rl-month1 python=3.10 -y
conda activate rl-month1

# Alternatively with venv
# python -m venv .venv && source .venv/bin/activate

# Install CUDA-matched PyTorch (use PyTorch selector for your OS/CUDA)
# Example for CUDA 12.1 (adjust based on selector output)
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

# Core stack (install after torch)
pip install -U transformers datasets peft trl bitsandbytes accelerate
pip install -U lighteval lm-eval  # evaluation toolchains
pip install -U unsloth             # optional speed/VRAM optimizations
```

Initialize Accelerate (single GPU)
```bash
accelerate config
# Choose: 1 GPU, bf16 if supported, otherwise fp16; defaults fine for now
```

Sanity check CUDA in PyTorch
```python
# python
import torch
print("CUDA available:", torch.cuda.is_available())
print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("CUDA version:", torch.version.cuda)
print("BF16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
```

Deliverables this week
- setup.md with: `nvidia-smi` output, PyTorch/CUDA versions, BF16 support.
- Working Python env with torch + HF stack installed [2-TRL](https://huggingface.co/docs/trl/en/index), [3-PEFT](https://huggingface.co/docs/peft/en/index).

---

## Week 2 — 4‑bit (QLoRA) load and smoke test

Objectives
- Load your baseline instruct model in 4‑bit NF4 (QLoRA‑style) and generate one response without OOM [4-QLoRA](https://arxiv.org/abs/2305.14314).
- Recommended models for this month: Qwen2.5‑1.5B‑Instruct or Phi‑3‑Mini‑Instruct [8-Qwen](https://qwenlm.github.io/blog/qwen2.5/), [9-Phi-3](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct).

Script: 4‑bit load + single generation
```python
# python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # or "microsoft/Phi-3-mini-128k-instruct"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # QLoRA's NF4 [4-QLoRA](https://arxiv.org/abs/2305.14314)
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb,
    device_map="auto",
    trust_remote_code=True  # needed for some model repos
)

prompt = "Explain why the sky appears blue in daytime, in 3 sentences."
inputs = tok(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    out = model.generate(
        **inputs,
        do_sample=False, temperature=0.0, top_p=1.0,
        max_new_tokens=200, repetition_penalty=1.1
    )

print(tok.decode(out[[0]](), skip_special_tokens=True))
print("Max memory (MB):", torch.cuda.max_memory_allocated()/1024/1024)
```

Tips
- If you hit OOM, fully close other GPU apps; try smaller model first; ensure no duplicate processes.
- If BF16 isn’t supported on your GPU, the script falls back to FP16 (acceptable).

Deliverables this week
- A successful 4‑bit load and one generated response with memory usage printed.

---

## Week 3 — Sanity inference and decoding policy

Objectives
- Run a reproducible 5‑prompt sanity check using fixed seeds and decoding.
- Decide and document a default decoding policy (temperature, top_p, max_new_tokens, stop sequences).

Script: fixed‑seed 5‑prompt sanity check
```python
# python
import os, time, random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

SEED = 123
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

model_id = "Qwen/Qwen2.5-1.5B-Instruct"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
)

prompts = [
    "You are a helpful assistant. Summarize: Why is the sky blue?",
    "Compute 23 × 17 and show your steps.",
    "Follow the format:\nAnswer:\nReason:\nQuestion: What is 81/9?",
    "Rewrite this sentence formally: \"I gotta pick up the kids at 5.\"",
    "List three reasons to test LLMs with fixed decoding."
]

def generate(p):
    inputs = tok(p, return_tensors="pt").to(model.device)
    start = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False, temperature=0.0, top_p=1.0,
            max_new_tokens=256, repetition_penalty=1.1
        )
    latency = time.time() - start
    text = tok.decode(out[[0]](), skip_special_tokens=True)
    return text, latency

for i, p in enumerate(prompts, 1):
    text, latency = generate(p)
    print(f"\n--- Prompt {i} ---\n{p}\n--- Output ---\n{text}\nLatency: {latency:.2f}s")

print("Max memory (MB):", torch.cuda.max_memory_allocated()/1024/1024)
```

Deliverables this week
- A short log with 5 prompts, outputs, latency, and max memory used.
- A `configs/decoding.yaml` (or similar) recording your default decoding policy:
  - temperature=0.0, top_p=1.0, max_new_tokens=256, repetition_penalty=1.1, stop=[].
- Note your seed policy (e.g., global seed=123) for reproducibility.

Why fixed decoding/seed?
- Ensures comparability across months and prevents accidental “wins” from sampling variance [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Week 4 — Baseline evaluation + registry + artifact capture

Objectives
- Automate a small baseline evaluation on GSM8K/BBH/MMLU slices using lm‑evaluation‑harness or LightEval [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Create an experiment registry (CSV/YAML).
- Snapshot environment + hardware and archive artifacts.

Option A: lm‑evaluation‑harness (recommended first)
```bash
# Install if not installed
pip install -U lm-eval

# Example run (limit to small subsets for speed)
# Notes:
# - model_args are forwarded to HF AutoModel.from_pretrained; load_in_4bit works with bitsandbytes backend.
# - trust_remote_code=True is often required for Qwen.
# - dtype=bfloat16 (or float16 if BF16 unsupported).
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --limit 100 \
  --output_path evals/baseline_qwen15b.json
```

Option B: LightEval (sanity round)
```bash
pip install -U lighteval

# Minimal sanity example (TruthfulQA MC variant just to confirm tooling works)
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"
```
- After tooling works, configure a GSM8K/BBH/MMLU subset run. LightEval docs include a Transformers backend and task configuration examples [6-LightEval](https://huggingface.co/docs/lighteval/en/index).

Experiment registry (CSV example)
```text
run_id,date,model_id,quant,compute_dtype,seed,temp,top_p,max_new_tokens,tasks,limit,metrics_json,torch,pytorch_cuda,transformers,trl,peft,bitsandbytes,accelerate
m1_baseline_001,2025-08-15,Qwen/Qwen2.5-1.5B-Instruct,4bit,native_bf16,123,0.0,1.0,256,"gsm8k,bbh,mmlu",100,evals/baseline_qwen15b.json,2.4.0,cu121,*,*,*,*,*
```

Snapshot environment + hardware
```bash
mkdir -p artifacts/m1_baseline
pip freeze > artifacts/m1_baseline/pip-freeze.txt
python -c "import torch, json, platform; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'platform': platform.platform()}, indent=2))" > artifacts/m1_baseline/torch_env.json
nvidia-smi -q > artifacts/m1_baseline/nvidia-smi-q.txt
```

Deliverables this week
- Baseline eval JSON outputs and a short markdown/CSV of key scores.
- Experiment registry row with all config knobs and package versions.
- Archived artifacts (scripts, outputs, logs) under a dated folder.

---

## Common pitfalls and quick fixes
- OOM on first load:
  - Close other GPU apps; ensure batch size 1; keep `max_new_tokens` modest (≤256).
  - Start with Qwen2.5‑1.5B or Phi‑3‑Mini before trying 3B+ [8-Qwen](https://qwenlm.github.io/blog/qwen2.5/), [9-Phi-3](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct).
- BF16 not supported:
  - Fall back to FP16 (already handled in scripts).
- Model formatting issues:
  - Use `trust_remote_code=True` for repos that require custom model classes.
- Slow downloads/model cache errors:
  - Set `HF_HOME` to a fast local SSD; retry.

---

## What you’ll hand off at the end of Month 1
- A functioning single‑GPU environment with PyTorch + TRL/PEFT/QLoRA stack [1-PyTorch](https://pytorch.org/get-started/locally/), [2-TRL](https://huggingface.co/docs/trl/en/index), [3-PEFT](https://huggingface.co/docs/peft/en/index), [4-QLoRA](https://arxiv.org/abs/2305.14314).
- Scripts for 4‑bit model load, fixed‑seed sanity inference, and baseline evaluation (lm‑eval and/or LightEval) [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- A reproducible decoding + seed policy, environment snapshot, and an experiment registry entry.
- A baseline score snapshot you’ll compare against after SFT in Month 2.

---

## Optional enhancements (if time remains)
- Try Unsloth for faster training and lower VRAM pressure; verify it loads your model and runs a tiny SFT step (no training needed yet) [5-Unsloth](https://docs.unsloth.ai/).
- Serve your baseline model via vLLM just to confirm serving works on your box (optional) [serving docs like vLLM are useful but not required this month].

---

## Map to your Month‑1 checklist
- Choose base model (Qwen2.5‑1.5B/3B or Phi‑3‑Mini) [8-Qwen](https://qwenlm.github.io/blog/qwen2.5/), [9-Phi-3](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct).
- Create env; install CUDA‑matched PyTorch [1-PyTorch](https://pytorch.org/get-started/locally/).
- Install: transformers, datasets, trl, peft, bitsandbytes, accelerate, lighteval, lm‑eval, unsloth [2-TRL](https://huggingface.co/docs/trl/en/index), [3-PEFT](https://huggingface.co/docs/peft/en/index), [4-QLoRA](https://arxiv.org/abs/2305.14314), [5-Unsloth](https://docs.unsloth.ai/), [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Verify 4‑bit load with BitsAndBytes NF4 and run inference [4-QLoRA](https://arxiv.org/abs/2305.14314).
- Run baseline eval and store outputs (JSON + logs) [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Create experiment registry and archive artifacts.

If you want, I can turn the scripts above into ready‑to‑run files and a mini project layout. Just tell me your OS (Linux/Windows/Mac w/ eGPU), GPU model, and CUDA version.

Confidence: 97%

---

Sources
1. [PyTorch — Get Started](https://pytorch.org/get-started/locally/)
2. [Hugging Face TRL docs](https://huggingface.co/docs/trl/en/index)
3. [Hugging Face PEFT docs](https://huggingface.co/docs/peft/en/index)
4. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
5. [Unsloth documentation](https://docs.unsloth.ai/)
6. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
7. [EleutherAI lm-evaluation-harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
8. [Qwen2.5 announcement](https://qwenlm.github.io/blog/qwen2.5/)
9. [Phi-3 Mini 128k Instruct model card](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct)


---

### Smol Course crosswalk (relevant modules)
- Instruction Tuning — env sanity checks and SFT setup (refs: 1‑HF, 2‑HF, 3‑arXiv)
- Evaluation (LightEval) — baseline checks and setup (refs: 6‑HF, 7‑GitHub)

---

### CS336 tie‑ins (recommended lectures)
- L1 Overview, tokenization — verify tokenizer/chat‑template choices during environment setup
- L2 PyTorch, resource accounting — enforce VRAM/time accounting and reproducibility habits
- L5 GPUs — fundamentals for single‑GPU constraints and profiling
