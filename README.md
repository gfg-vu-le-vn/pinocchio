# Pinocchio

This repository is a personal learning workspace for understanding large language models from the ground up.

The goal is not to collect finished production code. The goal is to build small, inspectable projects that explain how LLM systems work by implementing, testing, and iterating on the core ideas.

## Results so far

Every model below is written from scratch in PyTorch and trained on one 11 GB GPU.
Numbers come from the reports in each `reproduce_*/reports/` folder.

### 1. Transformer (Attention Is All You Need)

English → German translation, 99,905 Tatoeba pairs, same split for every size.
Source: [`phase_14_scale_comparison.md`](reproduce_attention_is_all_you_need/reports/phase_14_scale_comparison.md)

| Model | Parameters | Test loss (10k steps) | Test loss (50k steps) | Test accuracy (50k steps) |
| --- | ---: | ---: | ---: | ---: |
| Small | 16.0M | 1.522 | 1.377 | 72.28% |
| Medium | 30.0M | 1.279 | 1.168 | 76.58% |
| Large | 51.0M | 1.189 | 1.127 | 77.46% |

Larger models and longer training both help; Large is best at both budgets.

### 2. GPT-1: does pretraining transfer?

124M-parameter model (12 layers, 12 heads, width 768, context 512), one pass over a
BookCorpus-like corpus (724M tokens), then fine-tuned on GLUE. "Scratch" is the same
model with random weights. Same seed, same trainer, leakage-free validation splits.
Source: [`loop_5/README.md`](reproduce_gpt1/reports/loop_5/README.md)

| Task | Metric | Scratch | Pretrained | Gain |
| --- | --- | ---: | ---: | ---: |
| CoLA | MCC | 0.000 | 0.295 | +0.295 |
| SST-2 | accuracy | 0.789 | 0.881 | +0.092 |
| RTE | accuracy | 0.491 | 0.567 | +0.075 |
| QNLI | accuracy | 0.634 | 0.815 | +0.182 |
| MNLI | accuracy | 0.564 | 0.761 | +0.198 |
| MRPC | F1 | 0.644 | 0.814 | +0.169 |
| QQP | F1 | 0.606 | 0.742 | +0.136 |
| STS-B | Pearson | 0.067 | 0.754 | +0.687 |

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#2f6feb"
---
xychart-beta
    title "GPT-1: score gain from pretraining (pretrained minus scratch)"
    x-axis [CoLA, SST-2, RTE, QNLI, MNLI, MRPC, QQP, STS-B]
    y-axis "Gain" 0 --> 0.7
    bar [0.295, 0.092, 0.075, 0.182, 0.198, 0.169, 0.136, 0.687]
```

Pretraining improves all 8 tasks. One seed, so the gains are observations, not error bars.

### 3. GPT-2: data or capacity?

Validation perplexity on held-out text. D/N is tokens per parameter
(Chinchilla compute-optimal is about 20).
Source: [`phase_18_scaling.md`](reproduce_gpt2/reports/phase_18_scaling.md)

| Run | Layers | Params | Tokens | D/N | Val perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| loop1 | 4 | 103M | 10M | 0.10 | 389.5 |
| loop2 | 4 | 103M | 100M | 0.97 | 70.4 |
| loop3 | 6 | 128M | 100M | 0.78 | 63.6 |
| loop4 | 6 | 128M | 500M | 3.90 | 39.4 |

At this scale data is the binding resource: 5× more tokens cut perplexity by 38%,
while a deeper model (4 → 6 layers) at fixed data cuts it by 10%.

## Learning Roadmap

### Foundation sequence

The first 3 papers to learn/reproduce are:

1. Attention Is All You Need
   https://arxiv.org/pdf/1706.03762
   First milestone.
   Focus: encoder-decoder Transformer.
   Task: English → German machine translation.
2. GPT-1 — Improving Language Understanding by Generative Pre-Training
   https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
   Second milestone.
   Focus: decoder-only Transformer + pretraining then supervised fine-tuning.
3. GPT-2 — Language Models are Unsupervised Multitask Learners
   Third milestone.
   Focus: larger decoder-only language model + zero-shot / multitask behavior.

Your chosen order is: Attention Is All You Need → GPT-1 → GPT-2.

### Next six papers

These six milestones are ordered by conceptual dependency rather than publication
date. They move from compute allocation, to the modern decoder block, to
post-training, and finally to the internal mechanisms and representations that
produce model behavior.

4. Training Compute-Optimal Large Language Models (Chinchilla)
   https://arxiv.org/abs/2203.15556
   Leading word: scaling law.
   Focus: how model parameters and training tokens should be allocated under a
   fixed compute budget.
   Math: fit `L(N, D) = E + A/N^alpha + B/D^beta` while approximately holding
   training compute to `C = 6ND`.
   Reproduction: reuse the GPT-2 implementation, run small IsoFLOP sweeps over
   parameter count `N` and token count `D`, fit the scaling law, and predict the
   best model size for a held-out compute budget.
   Success evidence: the fixed-compute loss curves contain a measurable optimum,
   and the fitted law predicts the held-out optimum better than the naive choices
   "largest model" and "most data."

5. LLaMA — Open and Efficient Foundation Language Models
   https://arxiv.org/abs/2302.13971
   Leading word: modern block.
   Focus: the architectural recipe used by modern dense decoder-only LLMs:
   pre-RMSNorm, rotary positional embeddings (RoPE), and SwiGLU feed-forward
   layers.
   Math: verify the relative-position identity
   `(R_m q)^T (R_n k) = q^T R_(n-m) k` for RoPE.
   Reproduction: begin with a parameter-matched GPT-2 baseline and introduce
   RMSNorm, RoPE, and SwiGLU one at a time while holding data, tokens, optimizer,
   and compute approximately fixed.
   Success evidence: unit tests establish each mechanism's invariants, and the
   ablations reveal each change's effect on loss, optimization stability,
   throughput, and length extrapolation. This is an architectural reproduction,
   not an attempt to match LLaMA's billion-parameter benchmark results.

   Bridge before milestone 6 — PPO + GAE on classic control
   PPO: https://arxiv.org/abs/1707.06347 · GAE: https://arxiv.org/abs/1506.02438
   Folder: `reproduce_ppo/`.
   Leading word: trust region.
   Focus: learn the RL half of InstructGPT where an experiment takes minutes
   instead of hours: GAE's bias-variance dial and PPO's clipped surrogate on
   CartPole and LunarLander with a 2x64 MLP, then the same code on tokens.
   Math: `A_t = delta_t + gamma*lam*(1 - done_t)*A_{t+1}` with
   `delta_t = r_t + gamma*V(s_{t+1})*(1 - done_t) - V(s_t)`, and
   `L = E[min(rho*A, clip(rho, 1-eps, 1+eps)*A)]`.
   Reproduction: write `compute_gae` and `ppo_loss` against 17 given tests,
   retype the CleanRL-style trainer, then run one-knob ablations over `lam`,
   `gamma`, `eps`, update epochs, advantage normalisation and the time-limit
   bootstrap.
   Finish with toy RLHF: PPO with a per-token KL to a frozen copy of the
   `reproduce_gpt2` decoder against a scripted reward.
   Success evidence: CartPole solved in ≤150k steps and LunarLander > 200 at 1M
   steps over 3 seeds; each ablation's prediction checked against the return,
   explained-variance, KL and clipfrac panels; a `beta` sweep in the toy RLHF
   run that catches reward hacking.
   Guide: The 37 Implementation Details of PPO (Huang et al., ICLR Blog Track
   2022) and CleanRL's `ppo.py`, by the same author as the N+ paper below.

6. Training Language Models to Follow Instructions with Human Feedback
   (InstructGPT)
   https://arxiv.org/abs/2203.02155
   Folder: `reproduce_instructgpt/`.
   Leading word: alignment loop.
   Focus: the complete base model → supervised fine-tuning (SFT) → reward model
   → PPO pipeline, with a per-token KL penalty that keeps the learned policy
   near its SFT reference. One prompt pool, three label types: SFT prompts
   carry a human demonstration, RM prompts carry a ranking of `K = 4..9` model
   outputs, PPO prompts carry nothing.
   Math: train the reward model with pairwise Bradley-Terry loss averaged over
   the `K choose 2` pairs of one prompt,
   `-1/(K choose 2) * sum log sigmoid(r(x, y_preferred) - r(x, y_rejected))`,
   all pairs of a prompt in one batch element, one epoch. Then maximise
   `r(x, y) - beta * log(pi_RL(y|x) / pi_SFT(y|x))` with PPO, plus a
   `gamma`-weighted pretraining loss for PPO-ptx. Paper values: `beta = 0.02`,
   `gamma = 27.8`.
   Reproduction: mirror the paper's data structure on a small policy
   (Pythia-410m/1b-deduped to match the N+ paper, SmolLM2-360M or SmolLM
   v1 base, Qwen2.5-0.5B base, or the `reproduce_gpt2` decoder, all on
   disk). Two
   tracks with one code path. Core: TL;DR summarization on OpenAI's own
   released SFT posts and 92.9k human comparisons, following the N+ paper
   (the Stiennon et al. setting) plus three extensions that recover what N+
   omits from InstructGPT: multi-epoch SFT scored by the RM, PPO-ptx with an
   alignment-tax measurement, and a `beta` over-optimisation sweep. Stretch:
   general instructions, SFT on databricks-dolly-15k and oasst1, whose
   human-written demonstrations follow InstructGPT's use-case categories; RM
   on on-policy rankings of
   `K = 4` samples from the SFT checkpoint plus the human pair sets (oasst1
   rankings, hh-rlhf, WebGPT), a few hundred ranked by hand and the rest by a
   judge model; PPO on a disjoint prompt-only set with the frozen SFT model as
   reference. Compare base, SFT, and PPO on the same held-out prompts. Data
   inventory and combination rules: `reproduce_instructgpt/README.md`
   section 4.
   Success evidence: blind pairwise evaluation separates the three policies;
   SFT held-out loss overfits after epoch 1 while RM score and win rate keep
   rising; RM held-out accuracy approaches the human agreement ceiling and the
   shuffled-pairs ablation overfits where per-prompt batching does not; a
   `beta` sweep produces the over-optimisation curve (proxy reward up, KL up,
   gold win rate up then down); at least one reward-hacking episode is caught
   and fixed; a `gamma` sweep recovers pretraining perplexity and benchmark
   accuracy. Report the discrepancies: judge labels instead of contractors,
   category split instead of organisation split, 360M instead of 1.3B.
   Guide: The N+ Implementation Details of RLHF with PPO
   (https://arxiv.org/abs/2403.17031), the first open reproduction of OpenAI's
   TL;DR RLHF results, cataloguing the choices that decide whether PPO on text
   works: reward normalisation, end-of-sequence penalty, value head initialised
   from the RM, dropout off, advantage whitening, token-level KL. Its code
   assumes 8xH100; read it for the wiring.

7. Direct Preference Optimization: Your Language Model Is Secretly a Reward
   Model
   https://arxiv.org/abs/2305.18290
   Leading word: preference objective.
   Focus: deriving a direct classification loss for preference learning from the
   same KL-regularized reinforcement-learning objective used by RLHF.
   Reproduction: reuse the exact preference data and reference policy from the
   InstructGPT milestone; train DPO and compare it with SFT and PPO while sweeping
   the preference-strength parameter `beta`.
   Success evidence: compare preference win rate, KL divergence, reward margin,
   training stability, memory, and wall-clock cost. Explain where DPO matches PPO
   and where it fails rather than declaring a winner from one aggregate score.

8. In-context Learning and Induction Heads
   https://arxiv.org/abs/2209.11895
   Leading word: induction circuit.
   Focus: a concrete attention circuit that implements the pattern
   `[A][B] ... [A] → [B]`, and its relationship to the onset of in-context
   learning during training.
   Reproduction: train one-layer and two-layer attention-only Transformers on
   synthetic repeated-token sequences; track in-context loss throughout training,
   identify candidate induction heads, and intervene with head ablation or
   activation patching.
   Success evidence: the two-layer model develops the behavior, the measured
   attention pattern appears at the same training phase, and a targeted causal
   intervention damages the behavior substantially more than control ablations.

9. Toy Models of Superposition
   https://transformer-circuits.pub/2022/toy_model/index.html
   Leading word: superposition geometry.
   Focus: why a network can represent more sparse features than it has available
   dimensions, creating distributed and polysemantic internal representations.
   Reproduction: implement the paper's tied-weight ReLU toy model and sweep
   feature sparsity, relative importance, and hidden capacity. Recreate the
   feature-dimensionality and geometric phase-transition plots.
   Success evidence: recover the transition from feature dropping to
   superposition, inspect the learned polytopes, and connect the geometry to why
   individual LLM neurons often do not correspond to single human concepts.


### Reasoning extension

The nine milestones above end with a model that follows instructions and a
picture of how it represents features. None of them trains a model to *think
before answering*. That is a fourth training regime, after pretraining, SFT and
preference learning: reinforcement learning with verifiable rewards (RLVR).
DeepSeek-R1 (January 2025) showed that a base model trained with plain RL against
a checkable answer learns, on its own, to emit long chains of thought, to
re-check itself, and to spend more tokens on harder problems. It also introduced
the algorithm that makes this affordable, GRPO.

10. DeepSeek-R1 — Incentivizing Reasoning Capability in LLMs via Reinforcement
    Learning
    https://arxiv.org/abs/2501.12948
    Leading word: verifiable reward.
    Focus: the RL loop with no learned reward model and no critic. For each
    prompt, sample a group of `G` answers, score each with a deterministic
    verifier (right or wrong, well-formed or not), and push probability toward
    the answers that scored above the group mean.
    Math: GRPO replaces PPO's value network with the group statistic
    `A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)`, then applies the PPO clipped
    surrogate `min(rho_i A_i, clip(rho_i, 1-eps, 1+eps) A_i)` with
    `rho_i = pi_theta(o_i|q) / pi_old(o_i|q)`, minus a `beta`-weighted KL to the
    reference model. Two systems, not four: policy and frozen reference. This is
    why it fits on one card where PPO does not. Reward is a rubric of small
    verifiable terms (answer correct, integer present, exactly one `<think>` and
    one `<answer>` block), not one all-or-nothing score.
    Why this milestone breaks the from-scratch rule: RL can only amplify an
    answer the policy already produces with probability greater than zero
    ("patience is all you need"). A GPT-2-small trained here never solves a
    grade-school word problem, so its GRPO reward is identically zero and nothing
    is learned. The practical track therefore starts from an open pretrained
    model; the from-scratch track keeps the mechanism honest on a task our own
    model *can* sometimes solve.
    Reproduction, two tracks on the RTX 2080 Ti (11 GB):
    - Track A, from scratch: implement GRPO by hand in PyTorch on the
      `reproduce_gpt2` decoder (or the InstructGPT-milestone SFT checkpoint) for
      a synthetic verifiable task whose base success rate is measurably non-zero:
      multi-digit addition, sorting a short list, or the Countdown arithmetic
      game with a small target. Group size 8, `beta` 0.04, one prompt set,
      exact-match verifier. Compare against the PPO-with-critic loop from
      milestone 6 on the same prompts and rewards.
    - Track B, practical (Unsloth or TRL GRPO, QLoRA): Qwen2.5-1.5B-Instruct,
      which Unsloth reports trains with about 5 to 7 GB of VRAM, on GSM8K with
      the standard five reward functions (correctness, integer, soft format,
      strict format, XML tag count). Then repeat the recipe on an original task
      built the way the event-scheduling project did: define a problem a program
      can verify, generate the dataset synthetically, design a rubric (format,
      constraint satisfied, objective score), train, and evaluate on held-out
      prompts. Expect at least 300 steps before reward moves and 12 hours of
      training for a clean result.
    - Distillation as the comparison arm (Open-R1 step 1, scaled down): SFT the
      same 1.5B model on a few thousand verified R1 traces from
      OpenR1-Math-220k at matched GPU hours, then compare with the GRPO model and
      with SFT-then-GRPO (Open-R1 step 3). Open-R1's step 2, pure RL from a base
      model at scale, is out of reach here and is recorded as such.
    Success evidence: group-mean reward rises with steps on a fixed prompt set;
    held-out GSM8K accuracy improves over the untouched model and over the
    distillation arm at matched compute; response length and the rate of
    self-checking phrases change over training and are plotted; a causal
    intervention shows the reasoning matters (force an empty `<think>` block at
    inference and measure the accuracy drop against the trained model's own
    full traces); at least one reward-hacking episode is caught, described, and
    fixed by changing the rubric (the scheduling project saw the model learn
    format before it learned the overlap constraint); ablations remove the
    format terms, set `beta` to zero, and vary group size 4 versus 8. Report the
    discrepancy that the paper's "aha moment" is a large-model phenomenon and
    what the 1.5B model does instead.
    Prerequisite to verify first: huggingface.co is not reachable from this
    machine's network, so model weights and datasets must be obtained through
    a mirror or a manual download before this milestone can start.

    Guides for milestone 10, each used for a different part of the plan:

    | # | Guide | What it provides | Fit for this machine |
    |---|---|---|---|
    | 3 | [Open-R1: A Fully Open Reproduction of DeepSeek-R1](https://huggingface.co/blog/open-r1) (Hugging Face, github.com/huggingface/open-r1) | The reproduction roadmap in three steps: reasoning distillation (SFT on verified R1 traces, datasets OpenR1-Math-220k and Mixture-of-Thoughts) → pure RL to recreate R1-Zero → base model to SFT to RL. Reference `sft.py` and `grpo.py` recipes with accuracy, format and code-execution rewards. | Concepts fit; full reproduction does not. Its commands assume 8xH100. Used here for the distillation comparison arm and the SFT-then-GRPO ablation. |
    | 4 | [Train Your Own R1 Reasoning Model Locally](https://unsloth.ai/blog/r1-reasoning) (Unsloth; docs at docs.unsloth.ai, Reinforcement Learning Guide) | A GRPO tutorial for limited hardware. Qwen2.5-1.5B reasoning training in about 5 to 7 GB VRAM with QLoRA and vLLM sharing memory. Rules of thumb: QLoRA needs about as many GB as the model has billions of parameters, at least 300 steps before reward moves, models under 1.5B rarely emit thinking tokens, GSM8K reward functions. | Best practical match. Track B follows it directly. |
    | 5 | [I Trained a Language Model to Schedule Events with GRPO](https://huggingface.co/blog/anakin87/qwen-scheduler-grpo) (github.com/anakin87/qwen-scheduler-grpo) | A complete small project: define a verifiable problem (pick events by priority-weighted duration without overlap), generate the dataset synthetically, pick a base model, design a rubric of rewards (format, sorted, no overlap, score), train with GRPO, evaluate. Reports reward hacking and that the model learned format before the overlap constraint. | Good with a small model. The template for the original-task half of Track B and for the reward-hacking evidence. |

The complete order is: Attention Is All You Need → GPT-1 → GPT-2 → Chinchilla
→ LLaMA → PPO + GAE (bridge) → InstructGPT → DPO → In-context Learning and
Induction Heads → Toy Models of Superposition → DeepSeek-R1 (GRPO).

Read as training regimes: milestones 1 to 5 are pretraining (next-token loss),
6 and 7 are post-training from human preferences (SFT, reward model, PPO, DPO),
8 and 9 look inside the trained network, and 10 is post-training from verifiable
rewards, the regime behind today's reasoning models. Kept last because it
depends on the SFT and PPO machinery from milestone 6 and on the KL-to-reference
idea shared by 6, 7 and 10.

For every scaled-down reproduction, the goal is to reproduce a mechanism and a
causal result, not a headline benchmark number. Each milestone must include a
controlled baseline, at least one ablation or intervention, a regenerated central
figure or table, and an explanation of discrepancies from the paper.
