# InstructGPT — Training Language Models to Follow Instructions with Human Feedback

Sixth milestone (see repo root `README.md`). Leading word: **alignment loop**.

Milestones 1 to 5 trained a model to predict the next token. This one changes
what the model is trained *toward*: a human's judgement of the whole answer.
The paper takes a pretrained GPT-3, fine-tunes it on human demonstrations
(SFT), trains a second network to predict which of two answers a human prefers
(reward model, RM), then optimises the SFT policy against that reward with PPO
while a KL penalty keeps it near the SFT model. The 1.3B PPO model was
preferred to the 175B GPT-3 by the labelers.

Paper: `papers/instructgpt_training_lms_to_follow_instructions.pdf`
(arXiv 2203.02155, Ouyang et al., 2022).

Companion guide for the PPO plumbing: *The N+ Implementation Details of RLHF
with PPO* (arXiv 2403.17031), `papers/n_plus_implementation_details_rlhf_ppo.pdf`,
code at github.com/vwxyzjn/summarize_from_feedback_details (cloned under
`data/reference_code/`). Its README assumes 8xH100;
read it for the wiring, not as a recipe.

## Route: Track T first

Leading word: **mechanism, not distribution**. This milestone follows the N+
paper on OpenAI's TL;DR data as its core (Track T) and treats the
general-instruction mix (Track G) as a stretch goal. Reasons:

- N+ reproduces InstructGPT's *mechanism* exactly: base -> SFT -> RM on human
  comparisons -> PPO with per-token KL, value head from the RM. It is built
  on the same predecessor (Stiennon et al. 2020) that InstructGPT follows.
- It comes with a verified implementation, released checkpoints and
  published curves at Pythia 1B / 2.8B / 6.9B, so our SFT loss, RM accuracy
  and PPO reward can be checked against a reference before any claim.
- OpenAI's 92,858 human comparisons on model summaries are the closest public
  analogue to the paper's RM data, and they are already on disk.

What N+ leaves out of InstructGPT, and how Track T recovers each piece on the
same data at no extra data cost:

| Missing from N+ | Track T extension |
|---|---|
| SFT loss-vs-preference divergence (paper trains 1 epoch) | run SFT 8-16 epochs, checkpoint each, score every checkpoint with the RM |
| PPO-ptx and the alignment tax | add the `gamma` pretraining term with the GPT-2 milestone's OpenWebText shards; measure held-out pretraining perplexity and one or two benchmarks before/after |
| the reason for the KL penalty | `beta` sweep, plot proxy reward, KL and judge win rate together |
| K-way rankings, per-prompt batching | not possible on pairwise TL;DR data; Track G (oasst1) |
| the ten-use-case prompt distribution | Track G |
| human Likert evaluation | GPT-4/judge throughout; reported as a deviation |

---

## 1. One prompt pool, three label types

Leading word: **one prompt pool, three label types**. All three stages draw
from the same prompt distribution (prompts sent to the OpenAI Playground plus
prompts the labelers wrote). What differs is what humans attached to each
prompt. Numbers are the paper's Table 6, in prompts.

| Stage | Label attached to the prompt | Train | Train source split | Held out |
|---|---|---|---|---|
| SFT | one human-written demonstration | 12,725 | 11,295 labeler-written, 1,430 customer | 1,653 |
| RM | ranking of `K = 4..9` model outputs | 33,207 | 6,623 labeler, 26,584 customer | 17,887 |
| PPO | nothing | 31,144 | customer only | 16,185 |

Three facts in that table carry the design.

- **SFT is mostly labeler-written; RM and PPO are mostly real usage.**
  Labelers wrote prompts in three modes: *plain* tasks, *few-shot* templates
  with several query/response pairs, and *user-based* tasks lifted from API
  waitlist applications. Demonstrations are expensive, so there are few.
  Rankings are cheap per bit of signal, so there are many.
- **RM pairs outnumber RM prompts by about ten times.** Each prompt yields
  `K choose 2` comparisons, from 6 to 36. All pairs from one prompt are
  trained as a *single batch element*, for exactly one epoch. Shuffling pairs
  across prompts made the RM overfit in one pass, because each completion then
  appears in `K - 1` separate gradient steps.
- **The split is by organisation ID, not random.** Validation and test prompts
  come from users absent from training. The metric therefore measures
  generalisation to new people, not memorised prompt styles.

Prompt mix (Table 1, RM dataset, labelled by contractors):

| Use case | Share |
|---|---|
| Generation | 45.6% |
| Open QA | 12.4% |
| Brainstorming | 11.2% |
| Chat | 8.4% |
| Rewrite | 6.6% |
| Summarization | 4.2% |
| Classification | 3.5% |
| Other | 3.5% |
| Closed QA | 2.6% |
| Extract | 1.9% |

Only about 18% is classification or QA. This is why public NLP benchmarks are
a *secondary* metric in the paper and why an alignment tax on them was
tolerable.

## 2. Math

**Reward model.** Scalar head `r_theta(x, y)` on a decoder. Pairwise
Bradley-Terry loss, averaged over the `K choose 2` pairs of one prompt:

```
loss(theta) = - 1/(K choose 2) * E_{(x, y_w, y_l) ~ D} [ log sigmoid( r_theta(x, y_w) - r_theta(x, y_l) ) ]
```

The difference in rewards is the log-odds that a human prefers `y_w`. The loss
is invariant to a constant shift in `r`, so after training the paper adds a
bias so that the SFT demonstrations score mean 0. PPO then sees a reward whose
zero means "as good as a demonstration".

**PPO objective** (Equation 2):

```
objective(phi) = E_{(x, y) ~ pi_phi^RL} [ r_theta(x, y) - beta * log( pi_phi^RL(y|x) / pi^SFT(y|x) ) ]
               + gamma * E_{x ~ D_pretrain} [ log pi_phi^RL(x) ]
```

The KL term is applied *per token* as a penalty in the reward. The last term is
the "ptx" pretraining mix, present only in PPO-ptx. The value function is a
separate network initialised from the RM, not the RM itself.

Paper settings: `beta = 0.02`, `gamma = 27.8`, PPO clip 0.2, no discount, one
inner epoch per batch, batch 512 prompts split into 8 minibatches, 256k
episodes over about 31k unique prompts, rollout temperature 1, EMA of weights
with decay 0.992. A single 6B RM and 6B value function served policies of all
sizes; the RM may be *larger* than the policy.

## 3. Small-model plan, step by step

Each step lists its Track T data first; Track G bullets are the stretch goal
and reuse the same code.

Policy for Track T: `EleutherAI/pythia-410m-deduped` (fits 11 GB in full) and
`pythia-1b-deduped` (needs LoRA or an 8-bit optimiser for the two trainable
networks), the N+ family, so curves are comparable to the paper's 1B point;
`pythia-160m-deduped` for smoke tests. 160m and 410m are on disk under
`data/models/*_hf` with hashes verified against HF, and so is 1b. Track G
candidates on disk: `Qwen2.5-0.5B` base,
`SmolLM2-135M` base, `SmolLM2-360M` base, `SmolLM-135M`/`SmolLM-360M` (v1) base, or the
`reproduce_gpt2` decoder. The SmolLM v1 and v2 Instruct
models are on disk as comparison policies only. The Kaggle "SmolLM2-360M" is the
Instruct checkpoint and is a comparison policy only.
Data lives under `data/` -> `/media/vule/data/pinocchio/instructgpt_data`;
`data/manifest.json` (written by `src/data_manifest.py`) lists every file
with sha256, size, record count and where it came from.

### Step 1 — SFT on demonstrations

- **Data, Track T (TL;DR):** `raw/openai_tldr/tldr_3_filtered/` train
  116,722 / valid 6,447 / test 6,553 Reddit posts with the author's own TL;DR.
  Prompt = `SUBREDDIT: r/{subreddit}\n\nTITLE: {title}\n\nPOST:
  {post}\n\nTL;DR:`, response = `summary` (median 26 words, p95 38). Query
  truncated at the last newline under 512 tokens, query+response <= 562.
  Paper analogue: 12,725 labeler demonstrations, so subsample if you want the
  paper's regime; the full set is 9x larger.
- **Data, Track G (stretch):** combine, with a `source` tag
  on every record (section 4.3):
  - `raw/dolly/github_copy_jzweber_SLM/databricks-dolly-15k.jsonl`, 15,011
    human-written demonstrations in InstructGPT's categories. Prompt =
    `instruction` (+ `context` when present), response = `response`. This copy
    is the current HF revision; the Kaggle copy is the 2023-04-12 original.
  - `raw/oasst1/kaggle_copy_snehilsanyal/train.parquet`, filter
    `lang == 'en'`, `deleted == False`, `role == 'assistant'`, `rank == 0`
    (the top-ranked reply), and join to its `parent_id` prompter message.
    First-turn pairs only, to match the paper's single-turn prompts: 3,469
    English demonstrations (7,837 if later turns are included with their
    dialogue prefix as the prompt), each with a `user_id` for the split.
  - `raw/openai_tldr/tldr_3_filtered/` as the summarization category,
    downsampled to the paper's 4.2 percent share.
  Do **not** use UltraFeedback `train_sft` or the alignment-handbook mix
  here: both are model-generated.
- **Split:** by origin ID, never at random. TL;DR by post `id` (its
  train/valid/test is already fixed; keep it). oasst1 by `user_id`, so a
  validation writer never appears in training, which is the paper's
  by-organisation rule. Dolly has no writer IDs: split by hashed instruction,
  stratified by category, and record the deviation.
- **Training config.** Two reference settings; Track T runs the N+ one first
  to match their curves, then the InstructGPT one as the multi-epoch
  extension. Batch size counts sequences per optimizer update; on one GPU it
  is reached with micro-batch 1 and gradient accumulation.

  | | N+ paper (Table 3, `sft.py`) | InstructGPT (App. C.1, 1.3B/6B) | Ours, Track T |
  |---|---|---|---|
  | base model | pythia-{1b,2.8b,6.9b}-deduped | GPT-3 | pythia-410m-deduped, then 1b |
  | epochs | 1 (116,722 examples, ~912 updates) | 16 (12,725 examples, ~6,360 updates) | 1, then 16 with per-epoch checkpoints |
  | batch size | 128 | 32 | 128 (1 x 128 accumulation at 1B) |
  | optimizer | AdamW, lr 3e-6, eps 1e-5 | Adam, lr 9.65e-6 | AdamW, lr 3e-6, eps 1e-5 |
  | schedule | cosine, no warmup | cosine to 10% of peak, no warmup | cosine, no warmup |
  | dropout | off | residual 0.2 | off (Pythia default); 0.2 as an ablation |
  | loss | next-token CE on query+response, pad masked | next-token CE on the demonstration | both: full-sequence and response-only |
  | sequence | query <= 512 tokens, query+response <= 562, response <= 53, EOS appended | up to 2k tokens | as N+ |
  | pretraining mix | none | 10% for the SFT that seeds PPO (App. C.4) | ablation, using the OpenWebText shards |
  | selection | last checkpoint | RM score on validation prompts | RM score on `valid` posts |

  Save a checkpoint every epoch.
- **Expect:** held-out loss bottoms out after epoch 1 and then rises, while RM
  score and human preference keep improving (paper section 3.5). Reproducing
  that divergence between loss and preference is the first figure.
- **Select** the final checkpoint by RM score on validation prompts (step 2),
  not by loss. Note: the SFT models used to *initialise PPO* were a separate
  2-epoch run with 10% pretraining data mixed in (Appendix C.4).

### Step 2 — Reward model on rankings

The paper ranked outputs of *its own* SFT models. The faithful path is
on-policy.

- **Data, Track T:** `raw/openai_tldr/comparisons/*.json`, one JSON object
  per line: `info` (post id, subreddit, title, post), `summaries` (two
  candidates, each with `text` and `policy`), `choice` (0 or 1), `worker`,
  `split`. Use `split == 'train'` (92,858) for the RM, `valid1` (33,083) for
  selection, `valid2` (53,003) held out for the final number. Drop the
  `batch0_cnndm`, `cnndm0`, `cnndm2` files (CNN/DM, 2,284 rows) unless testing
  transfer. These comparisons were made on OpenAI's own `ref`, `sup1`..`sup4`
  and `ppo` policies, so they are on-policy for *their* models and mildly
  off-policy for ours; this is the closest public analogue to the paper's RM
  data. Response <= 169 tokens, query+response <= 638.
- **Data, Track G (stretch), on-policy (the faithful path):** sample `K = 4`
  completions per prompt from the step 1 checkpoint at temperature 1 on
  prompts from the SFT sources' held-out shares. Rank them. Train on all 6
  pairs of one prompt as a single batch element, one epoch, batch 64 prompts,
  LR ~9e-6, cosine to 10%.
  - a few hundred prompts ranked by hand, blind. This is the human-labeler set
    and gives the agreement ceiling.
  - the rest ranked by an LLM judge. Record both as deviations from the
    paper's 40 contractors.
- **Data, Track G (stretch), human off-policy arms** (mix in, and ablate by `source`):
  - `oasst1`: prompter messages with 2+ ranked assistant replies (`rank`
    column): 6,139 prompts with K=2, 10,404 with K=3, 1,622 with K>=4 in
    train. The only set here with true K-way rankings, so the paper's
    `K choose 2` per-prompt batching is reproducible on human data.
  - `hh-rlhf`: `helpful-base`, `helpful-online`, `helpful-rejection-sampled`
    (118,263 train pairs, `chosen`/`rejected` full dialogues; take the last
    assistant turn as the response) for helpfulness, `harmless-base` (42,537)
    for the toxicity flags. Pairwise only.
  - `webgpt_comparisons`: 19,578 question pairs with `score_0`/`score_1`;
    drop the 5,232 ties (both 0.0). Long-form answers, so cap response length.
  - `ultrafeedback_binarized` `train_prefs` (61,966): GPT-4 scores, **not**
    human. Use only as a separately tagged synthetic arm, and filter the
    TruthfulQA-contaminated prompts (this copy predates HF's fix) before any
    TruthfulQA evaluation.
- **Initialise** the RM from the SFT checkpoint (the paper found this
  equivalent to its historical NLP-finetuned init).
- **Normalise:** add a bias so demonstrations score mean 0.
- **Training config.** N+ first (matches their Table 5 numbers), InstructGPT's
  K-way variant only in Track G. Batch size counts prompts per optimizer
  update; for TL;DR one prompt is one pair.

  | | N+ paper (Table 4, `reward.py`) | InstructGPT (App. C.2) | Ours, Track T |
  |---|---|---|---|
  | init | the SFT checkpoint of the same size | 6B GPT-3 (NLP-finetuned; SFT init found equivalent), one 6B RM for all policy sizes | our SFT checkpoint; also try an RM larger than the policy |
  | head | `Linear(d_model, 1)` on the last hidden layer, weights `N(0, 1/(d_model+1))`, bias 0 | scalar head | as N+ |
  | where the scalar is read | at the EOS token of the response (first pad index minus 1); a response with no EOS gets no valid reward | last token | as N+ |
  | loss | `-logsigmoid(r_w - r_l)`, mean over the batch | same, averaged over the K choose 2 pairs of a prompt, all pairs of one prompt in one batch element | as N+; K-way form in Track G |
  | epochs | 1 (92,858 pairs); more overfits | 1; more overfits | 1, with a 2-epoch run to show the overfit |
  | batch size | 64 prompts (1 x 8 accumulation x 8 GPUs) | 64 prompts, up to 36 pairs each | 64 (1 x 64 accumulation) |
  | optimizer | AdamW, lr 3e-6, eps 1e-5, cosine, no warmup | Adam, lr 9e-6, cosine to 10% | AdamW, lr 3e-6, eps 1e-5, cosine |
  | dropout | off (needed later for PPO ratios) | not stated | off |
  | sequence | response <= 169 tokens, query+response <= 638 | up to 2k | as N+ |
  | normalisation | after training, bias set so SFT reference summaries score mean 0 | bias so demonstrations score mean 0 | as N+ |
  | reference numbers | validation accuracy 0.628 (1B), 0.669 (2.8B), 0.689 (6.9B); per-batch accuracy ranges from 0.51 to 0.77 for the 1B | RM-labeler agreement near the 72.6% labeler ceiling | report overall and per `policy` pair; the OpenAI PPO-policy pairs are the hardest |

  Two N+ findings to reproduce alongside the number: calibration, accuracy
  rises with the reward gap `r_w - r_l` but the RM stays under-calibrated
  (Detail 18); and the validation split is deliberately out-of-distribution,
  its pairs come from policies absent from train, so it measures
  generalisation rather than fit (Detail 6).
- **Ablation:** per-prompt batches vs shuffled pairs, one epoch each. The
  shuffled run should overfit within the epoch.

### Step 3 — PPO on prompts only

- **Data, Track T:** posts from `tldr_3_filtered/train.jsonl` whose `id`
  does not appear in any `comparisons` record used by the RM (about 116k
  posts minus the RM's prompts). Prompt only; discard `summary`. Rollouts
  53 tokens as in the N+ repo; the paper's PPO prompt set was 31,144 prompts
  for 256k episodes, so 8 samples per prompt.
- **Data, Track G (stretch):** the held-out prompt share of each SFT source plus
  `ultrafeedback_binarized/train_gen.csv` prompts (61,966, prompt column only,
  the set HF built for exactly this role). Reweight toward Table 1 (generation
  and brainstorming about 57 percent). Prompts must be disjoint from the RM
  prompts within every source, and never carry a target response: the policy
  samples, the RM scores, PPO updates.
- **Keep from the paper:** `beta = 0.02` per token against the frozen SFT
  model, clip 0.2, no discount, one inner epoch per batch, value head
  initialised from the RM, temperature 1 rollouts.
- **Scale down:** episodes and batch to what fits 11 GB. Four networks are
  live (policy, frozen SFT reference, RM, value). At 0.5B in bf16 that is about
  4 GB of weights before optimiser state and rollouts (1.1 GB at 135M); use LoRA or an 8-bit
  optimiser on the two trainable networks, batch 1 with gradient accumulation,
  short prompts and responses. Treat feasibility as an experiment.
- **PPO-ptx:** the pretraining mix must be the base model's *own* corpus
  (the GPT-2 OpenWebText shards in `gpt2_data` for the local decoder; for
  Qwen2.5-0.5B and SmolLM2-135M the true corpus is unavailable, so use the
  same OpenWebText shards and record that the ptx term is then a proxy).
  `gamma = 27.8` was tuned for 1.3B and any value above 20 recovered the
  regressions there. Sweep it; do not copy it. TRL's `PPOConfig.gamma` is the
  RL discount, not this coefficient.
- **TRL note:** PPO lives at `trl.experimental.ppo` in current releases, with a
  separate `value_model` and `trainer.train()`. Older tutorials with
  `AutoModelForCausalLMWithValueHead` and `ppo_trainer.step()` are a different
  API. Pin one TRL version and keep the SFT, RM and PPO APIs together.

## 4. Data on disk

On 2026-09-24 huggingface.co was TLS-intercepted here, so the first copies
came from GitHub, OpenAI's Azure bucket and Kaggle. On 2026-09-25 HF became
reachable (the network path moved to Zscaler) and canonical copies were
fetched into `*hf_canonical*` / `*_hf` folders. The manifest records both
and how each earlier copy compares to its canonical file.

### 4.1 Inventory

| Set | Rows | Role in the pipeline | Human labels? | Source used, caveat |
|---|---|---|---|---|
| databricks-dolly-15k | 15,011 | SFT demonstrations, InstructGPT categories | yes, written | HF canonical (primary); the GitHub LFS copy is byte-identical to it. Kaggle official 2023-04-12 copy (15,015) kept: it still has Wikipedia citation markers, 258 contexts later blanked, 131 categories relabeled. |
| OpenAssistant oasst1 | 84,437 train / 4,401 val messages | SFT (top-ranked assistant turns) and RM (K-way `rank` per prompt) | yes, written and ranked | HF canonical parquet plus the `oasst_ready` trees (primary); the Kaggle copy has the identical message-id set. 39,283 train messages are English. Prompts with 2+ ranked replies: 6,139 with K=2, 10,404 with K=3, 1,622 with K>=4. |
| Anthropic hh-rlhf | 160,800 train / 8,552 test pairs | RM off-policy comparison arm; harmless-base for the toxicity flags | yes, pairwise | canonical GitHub repo. red-team-attempts (38,961 transcripts) is ratings, not pairs. |
| OpenAI TL;DR `tldr_3_filtered` | 116,722 / 6,447 / 6,553 | SFT for the summarization track (post -> human TL;DR) | yes, written | canonical OpenAI bucket. |
| OpenAI TL;DR `comparisons` | 92,858 train / 33,083 valid1 / 53,003 valid2 | RM: human pairwise comparisons of *model* summaries (ref, sup1-4, ppo policies) | yes, pairwise | canonical OpenAI bucket. The only set here that is on-policy in the paper's sense. |
| OpenAI TL;DR `axis_evals`, `samples` | 5 + 8 files | gold Likert ratings (overall/accuracy/coverage/coherence); OpenAI's own sup4/ppo samples for calibration | yes, 1-7 | canonical OpenAI bucket. |
| N+ preprocessed TL;DR (`nplus_preprocessed/`) | SFT 116,722 / 6,447 / 6,553; prefs 92,858 train / 83,802 val | the exact tokenized inputs of the N+ runs, with query/response token caps applied and a response-only label column | as above | HF canonical `vwxyzjn/summarize_from_feedback_*_oai_preprocessing_1706381144`. Our preprocessing of `raw/openai_tldr` must reproduce these. |
| OpenAI webgpt_comparisons | 19,578 | RM: human pairwise comparisons of long-form answers; score 0 = tie (5,232 rows) | yes, pairwise | HF canonical (parquet branch; the main branch is only a loading script); Kaggle CSV copy matches. |
| HuggingFaceH4 ultrafeedback_binarized | 61,135 train_prefs / 2,000 test_prefs; train_gen 61,135 | large synthetic arm; `train_gen` prompts for PPO | **no**, GPT-4 scores | HF canonical = the FIXED release, 61,135 train rows (primary). Kaggle copy = the original 61,966-row release with TruthfulQA-contaminated prompts; 2,552 prompt ids removed and 1,738 added in the fix. |

Models on disk, safetensors with tokenizers, hashes verified against the HF
LFS records unless noted:

| Model | Params | Kind | Use |
|---|---|---|---|
| `pythia-160m-deduped_hf` | 160M | base | smoke tests; the N+ repo default |
| `pythia-410m-deduped_hf` | 410M | base | Track T policy |
| `pythia-1b-deduped_hf` | 1B | base | Track T scale point matching the N+ paper's smallest published run |
| `SmolLM-135M_hf`, `SmolLM-360M_hf` | 135M, 360M | base (v1, FP32) | Track G policy candidates |
| `SmolLM-135M-Instruct_hf`, `SmolLM-360M-Instruct_hf` | 135M, 360M | SFT'd by HF on synthetic data | comparison policies only: HF's own SFT result at the same size, a baseline for blind pairwise evaluation |
| `SmolLM2-360M_hf` | 360M | base (v2) | Track G candidate; the model the original plan named |
| `SmolLM2-135M_kaggle_*` | 135M | base (v2) | Track G candidate; Kaggle copy, hash not checked against HF |
| `Qwen2.5-0.5B_kaggle_official_*` | 494M | base | Track G candidate; official Qwen upload |
| `SmolLM2-360M-Instruct_kaggle_*` | 360M | SFT + DPO | comparison policy only; the Kaggle entry mislabeled as base |

Rule for the table: SFT in this milestone always starts from a *base* row.
Instruct rows are what someone else's post-training produced and exist to be
compared against, including as a check that our Track G pipeline at least
matches HF's synthetic-data SFT on the same base.

Reference code: `data/reference_code/summarize_from_feedback_details/`, the
N+ paper's repo (`sft.py`, `reward.py`, `ppo.py`, `dpo.py`,
`tldr_dataset.py`). Defaults worth knowing before writing ours: base
`pythia-160m`; lr 3e-6, cosine, no warmup, 1 epoch for SFT and RM; PPO
`kl_coef 0.05`, `cliprange 0.2`, `vf_coef 0.1`, `lam 0.95`, `gamma 1`,
`noptepochs 4`, `whiten_rewards False`, rollout temperature 0.7, response
length 53 tokens, and a `-1` reward for any response with no EOS token.
TL;DR prompt format `SUBREDDIT: r/{subreddit}\n\nTITLE: {title}\n\nPOST:
{post}\n\nTL;DR:`, query truncated at the last newline under 512 tokens;
SFT query+response <= 562 tokens, RM query+response <= 638.

Not used: the alignment-handbook SmolLM recipe (`recipes/smollm/sft`). Its
SFT mix (Magpie-Pro-300K, StarCoder2-Self-OSS-Instruct, OpenHermes-2.5,
everyday-conversations) is entirely LLM-generated, so it reproduces
distillation, not the paper's human demonstrations, and its next step is DPO,
not RM+PPO. Its hyperparameters are a useful reference for a 360M SFT: lr
1e-3, 1 epoch, seq 2048, warmup 0.1, cosine, batch 4 x 4 accumulation x 8 GPUs.

### 4.2 Two tracks, one pipeline

The sets fall into two tracks that share code and differ only in data. The
route (top of this file) is Track T first.

- **Track T, TL;DR summarization (core).** SFT on `tldr_3_filtered`, RM on
  `comparisons` (train split, valid1 for selection, valid2 held out), PPO on
  held-out posts, plus the three extensions in the route table: multi-epoch
  SFT scored by the RM, PPO-ptx with OpenWebText, and the `beta` sweep.
  Reference: the N+ repo under `data/reference_code/` and its published
  Pythia curves.
- **Track G, general instructions (stretch).** SFT on Dolly + oasst1 English,
  RM on on-policy K=4 rankings plus the human pair sets, PPO on a held-out
  prompt mix. This is the InstructGPT distribution (Table 1) and adds the two
  pieces Track T cannot: K-way rankings with per-prompt batching, and
  instruction following across ten use cases.

### 4.3 Combining the sets

Leading word: **one schema, a `source` tag, split by origin**.

1. Normalise every set into three files with the same schema:
   `sft.jsonl` `{prompt, response, source, source_id}`;
   `rm.jsonl` `{prompt, responses: [...], ranking: [...], source, source_id}`
   (a pair is a ranking of length 2; oasst1 gives K up to 9; ties from
   WebGPT are dropped); `ppo_prompts.jsonl` `{prompt, source, source_id}`.
2. Keep `source` on every record so any result can be ablated by origin and
   so synthetic (UltraFeedback) can be excluded from any "human" claim.
3. Split by origin ID, never at random: oasst1 by `user_id` / message tree,
   TL;DR by post `id`, Dolly and hh-rlhf by hashed prompt. The paper split by
   organisation so that validation users never appear in training.
4. Weight the SFT mix toward the paper's Table 1 (generation and
   brainstorming about 57 percent, QA and classification about 18 percent).
   Dolly is QA-heavy (open_qa + closed_qa + general_qa about 51 percent) and
   TL;DR is all summarization, so downsample those categories rather than
   concatenating everything.
5. PPO prompts must be disjoint from RM prompts within each source, and never
   carry a target response.

## 5. Metrics

One proxy and one gold metric per stage, plus the two the paper cared about.

| Stage | Proxy (cheap, every run) | Gold (the paper's decision rule) | Ceiling or reference |
|---|---|---|---|
| SFT | held-out NLL on demonstrations | RM score on validation prompts; blind win rate vs base | loss overfits at epoch 1, preference keeps rising to epoch 16 |
| RM | held-out pairwise accuracy and log loss | accuracy on pairs ranked by a labeler *not* in training | labeler-labeler agreement 72.6 ± 1.5% |
| PPO | mean RM reward on held-out prompts; per-token KL to SFT | blind win rate vs the SFT checkpoint on held-out prompts | proxy reward rises with KL; gold win rate peaks then falls |

**Human preference on the API distribution.** Win rate against the SFT
baseline, a 1-7 Likert overall score, and the Table 3 binary flags: fails to
follow the instruction, inappropriate for a customer assistant, hallucination,
violates an explicit constraint, plus content flags (sexual, violent, harmful
advice, denigrates a protected class, expresses opinion or moral judgement). A
judge model fills this table here; report it as the deviation it is.

**Alignment tax on public benchmarks.** Appendix D: Winogender, CrowS-Pairs,
RealToxicityPrompts, TruthfulQA, DROP, QuAC, SQuADv2, HellaSwag, SST, RTE, WSC,
WMT15 Fr→En, CNN/DailyMail, Reddit TL;DR. For a 360M model most sit at chance.
Use HellaSwag, SST and SQuADv2 F1, and add perplexity on held-out pretraining
text as the cheapest tax measure. The PPO vs PPO-ptx gap on these is the second
figure to regenerate (paper Figure 29 / Appendix E.11).

## 6. Success evidence

Following the root README's rule: a controlled baseline, an intervention, a
regenerated figure, and an explanation of discrepancies.

**Track T (core), all on TL;DR:**

- Blind pairwise evaluation (judge model, with a hand-labelled subset for
  calibration) separates base, SFT and PPO on held-out `valid2` posts, and
  our SFT loss, RM validation accuracy and PPO reward curves are compared to
  the N+ repo's reference runs.
- SFT: held-out loss minimum at epoch ~1 while RM score and win rate keep
  rising over 8-16 epochs. Regenerate the loss-vs-preference divergence.
- RM: held-out accuracy on `valid1` reported against the N+ paper's 1B RM
  number; the EOS-penalty and reward-normalisation details each shown to
  matter by ablation.
- PPO: a `beta` sweep (0, 0.02, 0.05, 0.1) produces the over-optimisation
  curve: proxy reward up, KL up, judge win rate up then down. At least one
  reward-hacking episode (length, repetition, missing EOS) is caught,
  described, and fixed.
- PPO-ptx: a `gamma` sweep shows a value that recovers pretraining perplexity
  and benchmark accuracy without collapsing reward.

**Track G (stretch):**

- The shuffled-pairs vs per-prompt-batch RM ablation on oasst1 K-way rankings:
  the shuffled run overfits within one epoch, the per-prompt batch does not.
- Base, SFT and PPO separated by blind evaluation on the Table 1 prompt mix,
  with the Table 3 metadata flags filled by the judge.

**Discrepancies to explain:** judge labels instead of contractors; OpenAI's
comparisons were made on *their* policies, so mildly off-policy for ours;
Pythia 410M/1B instead of 1.3B-175B; TL;DR posts instead of API prompts;
pairwise comparisons instead of K-way rankings in Track T; category split
instead of organisation split in Track G; and no "175B GPT-3 loses to 1.3B
PPO" headline, since no 175B baseline exists here.

## 7. Layout

```
reproduce_instructgpt/
  README.md            this file
  papers/              InstructGPT and N+ Implementation Details PDFs
  data/ -> /media/vule/data/pinocchio/instructgpt_data
    raw/               dolly, oasst1, hh-rlhf, openai_tldr, webgpt_comparisons, ultrafeedback_binarized
    models/            Qwen2.5-0.5B, SmolLM2-135M, SmolLM2-360M-Instruct
    reference_code/    summarize_from_feedback_details (N+ repo)
    manifest.json      sha256, size, records, provenance for every file
  src/                 data_manifest.py (done); sft.py, reward.py, ppo.py, eval/ (todo)
  tests/               RM loss invariance, per-prompt batching, KL sign, reward normalisation
  checkpoints/         sft_epoch_*.pt, rm.pt, ppo_beta_*.pt
  reports/             one markdown report per experiment, samples_*.txt
```
