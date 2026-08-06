# Phase 9: Overfit 100 examples

Leading word: capacity.

- Result: PASS
- Device: `cuda`
- Steps: 500
- Initial loss: `10.911525`
- Final loss: `0.030681`
- Teacher-forced target-token accuracy: `100.00%`
- Exact prompt-only greedy generations: `100/100` (`100.00%`)
- Source copies: `0`
- Checkpoint reload reproduces fixed outputs: `True`

## Fixed-example prediction dynamics

| Step | Loss | Token accuracy | Fixed exact |
| ---: | ---: | ---: | ---: |
| 1 | 10.498834 | 3.73% | 0/4 |
| 250 | 0.212498 | 100.00% | 4/4 |
| 500 | 0.030681 | 100.00% | 4/4 |

## Final fixed outputs

- EN: I love you.
  - Expected: `Ich liebe dich. <eos>`
  - Generated: `Ich liebe dich. <eos>`
  - Exact: `True`
- EN: Where is the train station?
  - Expected: `Wo ist der Bahnhof? <eos>`
  - Generated: `Wo ist der Bahnhof? <eos>`
  - Exact: `True`
- EN: This is my house.
  - Expected: `Das ist mein Haus. <eos>`
  - Generated: `Das ist mein Haus. <eos>`
  - Exact: `True`
- EN: Thank you very much.
  - Expected: `Vielen Dank. <eos>`
  - Generated: `Vielen Dank. <eos>`
  - Exact: `True`

## Configuration

```json
{
  "num_examples": 100,
  "block_size": 128,
  "n_layer": 4,
  "n_head": 4,
  "n_embd": 256,
  "batch_size": 16,
  "learning_rate": 0.0003,
  "dropout": 0.0,
  "weight_decay": 0.0,
  "max_steps": 5000,
  "eval_interval": 250,
  "loss_threshold": 0.05,
  "token_accuracy_threshold": 0.98,
  "exact_generation_threshold": 0.9,
  "seed": 7
}
```
