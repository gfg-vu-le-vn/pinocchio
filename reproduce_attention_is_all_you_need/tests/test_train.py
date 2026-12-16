import tempfile
import unittest
from pathlib import Path

import torch

from reproduce_attention_is_all_you_need.src.model import TinyGPT, TinyGPTConfig
from reproduce_attention_is_all_you_need.src.train import greedy_generate, load_checkpoint, save_checkpoint
from reproduce_attention_is_all_you_need.src.train import OverfitConfig, OverfitResult
from reproduce_attention_is_all_you_need.src.train_overfit_100 import (
    FIXED_PAIRS,
    PhaseNineConfig,
    PhaseNineResult,
    phase_nine_passed,
    tensorize_items,
)
from reproduce_attention_is_all_you_need.src.train_small import (
    SmallRunConfig,
    cosine_learning_rate,
    deterministic_split,
    with_model_preset,
)
from reproduce_attention_is_all_you_need.src.evaluate import (
    EvaluationChecks,
    automatic_category,
    has_german_signal,
    has_repeated_ngram,
)
from reproduce_attention_is_all_you_need.src.diagnose import parse_learning_curve
from reproduce_attention_is_all_you_need.src.training_format import DecoderOnlyItem


class ScriptedTinyGPT(TinyGPT):
    def __init__(self) -> None:
        super().__init__(TinyGPTConfig(vocab_size=8, block_size=8, n_layer=1, n_head=1, n_embd=8))

    def forward(self, input_ids, labels=None, attention_mask=None):
        output = super().forward(input_ids, labels=labels, attention_mask=attention_mask)
        output.logits.fill_(-1_000.0)
        next_token = 4 if input_ids.shape[1] == 2 else 5
        output.logits[:, -1, next_token] = 1_000.0
        return output


class PhaseEightTrainingTest(unittest.TestCase):
    def test_greedy_generation_returns_new_tokens_and_stops_at_eos(self) -> None:
        model = ScriptedTinyGPT()
        generated = greedy_generate(model, prompt_ids=[1, 2], eos_token_id=5, max_new_tokens=6)
        self.assertEqual(generated, [4, 5])

    def test_checkpoint_round_trip_preserves_parameters(self) -> None:
        model = TinyGPT(TinyGPTConfig(vocab_size=11, block_size=8, n_layer=1, n_head=1, n_embd=8))
        result = OverfitResult(2.0, 0.01, 10, ())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "checkpoint.pt"
            save_checkpoint(path, model, OverfitConfig(), result)
            loaded = load_checkpoint(path, torch.device("cpu"))

        for expected, actual in zip(model.parameters(), loaded.parameters()):
            self.assertTrue(torch.equal(expected, actual))


class PhaseNineTrainingTest(unittest.TestCase):
    def test_tensorize_items_pads_variable_sequences(self) -> None:
        items = (
            DecoderOnlyItem([1, 2, 3], [-100, 2, 3], [1, 1, 1], 1, 2, "a"),
            DecoderOnlyItem([4, 5], [-100, 5], [1, 1], 1, 1, "b"),
        )
        tensors = tensorize_items(items, pad_token_id=0)
        self.assertEqual(tensors["input_ids"].tolist(), [[1, 2, 3], [4, 5, 0]])
        self.assertEqual(tensors["labels"].tolist(), [[-100, 2, 3], [-100, 5, -100]])
        self.assertEqual(tensors["attention_mask"].tolist(), [[1, 1, 1], [1, 1, 0]])

    def test_phase_nine_gate_requires_loss_accuracy_generation_and_no_copying(self) -> None:
        config = PhaseNineConfig()
        passing = PhaseNineResult(10.0, 0.04, 0.99, 90, 0, 100, (), ())
        self.assertTrue(phase_nine_passed(passing, config))
        self.assertFalse(
            phase_nine_passed(
                PhaseNineResult(10.0, 0.04, 0.99, 90, 1, 100, (), ()), config
            )
        )

    def test_fixed_examples_match_readme_prompts(self) -> None:
        self.assertEqual(len(FIXED_PAIRS), 4)
        self.assertEqual(FIXED_PAIRS[1][0], "Where is the train station?")


class PhaseTenTrainingTest(unittest.TestCase):
    def test_split_is_reproducible_disjoint_and_exhaustive(self) -> None:
        first = deterministic_split(100, seed=11)
        second = deterministic_split(100, seed=11)
        self.assertEqual(first, second)
        self.assertEqual((len(first.train), len(first.valid), len(first.test)), (90, 5, 5))
        self.assertEqual(set(first.train) & set(first.valid), set())
        self.assertEqual(set(first.train) & set(first.test), set())
        self.assertEqual(set(first.valid) & set(first.test), set())
        self.assertEqual(set(first.train + first.valid + first.test), set(range(100)))

    def test_split_rejects_invalid_fractions(self) -> None:
        with self.assertRaisesRegex(ValueError, "less than one"):
            deterministic_split(100, train_fraction=0.9, valid_fraction=0.1)

    def test_cosine_schedule_warms_up_then_reaches_the_configured_floor(self) -> None:
        config = SmallRunConfig(
            max_steps=100,
            warmup_steps=10,
            learning_rate=1e-3,
            min_learning_rate_ratio=0.1,
        )
        self.assertAlmostEqual(cosine_learning_rate(0, config), 1e-4)
        self.assertAlmostEqual(cosine_learning_rate(9, config), 1e-3)
        self.assertAlmostEqual(cosine_learning_rate(10, config), 1e-3)
        self.assertAlmostEqual(cosine_learning_rate(100, config), 1e-4)

    def test_medium_preset_matches_the_phase_fourteen_run_d_shape(self) -> None:
        config = with_model_preset(SmallRunConfig(), "medium")
        self.assertEqual((config.n_layer, config.n_head, config.n_embd), (6, 6, 384))

    def test_large_preset_matches_the_phase_fourteen_run_e_shape(self) -> None:
        config = with_model_preset(SmallRunConfig(), "large")
        self.assertEqual((config.n_layer, config.n_head, config.n_embd), (8, 8, 512))

    def test_elarge_and_xlarge_presets_double_large_width(self) -> None:
        elarge = with_model_preset(SmallRunConfig(), "elarge")
        xlarge = with_model_preset(SmallRunConfig(), "xlarge")
        self.assertEqual((elarge.n_layer, elarge.n_head, elarge.n_embd), (8, 16, 1024))
        self.assertEqual((xlarge.n_layer, xlarge.n_head, xlarge.n_embd), (12, 16, 1024))


class PhaseElevenEvaluationTest(unittest.TestCase):
    def test_detects_german_signal_without_claiming_translation_quality(self) -> None:
        self.assertTrue(has_german_signal("Ein Mann sitzt auf dem Stuhl."))
        self.assertTrue(has_german_signal("Grünes Fahrrad"))
        self.assertFalse(has_german_signal("A man sits on a chair."))

    def test_detects_repeated_trigrams(self) -> None:
        self.assertTrue(has_repeated_ngram("spielt auf dem Weg und spielt auf dem Weg"))
        self.assertFalse(has_repeated_ngram("Ein Mann spielt auf dem Weg"))

    def test_mechanical_failures_override_human_category(self) -> None:
        checks = EvaluationChecks(True, False, True, False, True, True, True)
        self.assertEqual(automatic_category(checks), "SOURCE_COPY")
        checks = EvaluationChecks(False, False, True, True, False, False, True)
        self.assertEqual(automatic_category(checks), "EMPTY")


class PhaseTwelveDiagnosisTest(unittest.TestCase):
    def test_parses_learning_curve_and_ignores_other_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.md"
            path.write_text(
                "| Step | Train | Valid | Accuracy |\n"
                "| ---: | ---: | ---: | ---: |\n"
                "| 500 | 3.2 | 2.5 | 53% |\n"
                "| 1000 | 2.2 | 2.0 | 61% |\n",
                encoding="utf-8",
            )
            self.assertEqual(parse_learning_curve(path), [(500, 3.2, 2.5), (1000, 2.2, 2.0)])


if __name__ == "__main__":
    unittest.main()
