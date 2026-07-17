import math
import unittest

import torch
from torch.nn import functional as F

from reproduce_attention_is_all_you_need.src.model import TinyGPT, TinyGPTConfig
from reproduce_attention_is_all_you_need.src.training_format import IGNORE_INDEX


class TinyGPTTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.config = TinyGPTConfig(vocab_size=31, block_size=8, n_layer=2, n_head=2, n_embd=16)
        self.model = TinyGPT(self.config)

    def test_forward_returns_vocab_logits_and_shifted_loss(self) -> None:
        input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]], dtype=torch.long)
        labels = torch.tensor(
            [[IGNORE_INDEX, IGNORE_INDEX, 3, 4], [IGNORE_INDEX, 6, IGNORE_INDEX, IGNORE_INDEX]],
            dtype=torch.long,
        )
        attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long)

        output = self.model(input_ids, labels=labels, attention_mask=attention_mask)

        self.assertEqual(output.logits.shape, (2, 4, 31))
        self.assertIsNotNone(output.loss)
        expected = F.cross_entropy(
            output.logits[:, :-1, :].reshape(-1, 31), labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX
        )
        self.assertTrue(torch.allclose(output.loss, expected))

    def test_causal_mask_prevents_future_tokens_from_affecting_earlier_logits(self) -> None:
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        second = torch.tensor([[1, 2, 9, 10]], dtype=torch.long)
        with torch.no_grad():
            first_logits = self.model(first).logits
            second_logits = self.model(second).logits
        self.assertTrue(torch.allclose(first_logits[:, :2], second_logits[:, :2], atol=1e-6))

    def test_tied_embeddings_and_parameter_count(self) -> None:
        self.assertIs(self.model.token_embedding.weight, self.model.lm_head.weight)
        self.assertGreater(self.model.num_parameters, 0)

    def test_initial_loss_is_near_log_vocab_size(self) -> None:
        input_ids = torch.randint(0, self.config.vocab_size, (32, 8), dtype=torch.long)
        labels = input_ids.clone()
        labels[:, :2] = IGNORE_INDEX
        loss = self.model(input_ids, labels=labels).loss
        self.assertIsNotNone(loss)
        self.assertLess(abs(float(loss.detach()) - math.log(self.config.vocab_size)), 1.0)

    def test_rejects_invalid_config_and_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            TinyGPTConfig(vocab_size=10, n_head=3, n_embd=16)
        with self.assertRaisesRegex(ValueError, "block_size"):
            self.model(torch.ones((1, 9), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
