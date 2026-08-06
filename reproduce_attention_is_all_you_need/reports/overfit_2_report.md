# Phase 8: Overfit two examples

Leading word: memorization.

- Result: PASS
- Device: `cuda`
- Steps: 700
- Initial loss: `10.813072`
- Final loss: `0.016043`
- Loss threshold: `0.020000`
- Checkpoint reload reproduces outputs: `True`

## Prompt-only greedy generations

- EN: I love you.
  - Expected: `Ich liebe dich. <eos>`
  - Generated: `Ich liebe dich. <eos>`
  - Exact token match: `True`
- EN: Good morning.
  - Expected: `Guten Morgen. <eos>`
  - Generated: `Guten Morgen. <eos>`
  - Exact token match: `True`

## Configuration

```json
{
  "block_size": 128,
  "n_layer": 2,
  "n_head": 2,
  "n_embd": 128,
  "dropout": 0.0,
  "learning_rate": 0.0003,
  "weight_decay": 0.0,
  "max_steps": 5000,
  "eval_interval": 100,
  "loss_threshold": 0.02,
  "seed": 7
}
```
