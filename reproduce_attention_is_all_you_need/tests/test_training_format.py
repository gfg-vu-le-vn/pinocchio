import json
import tempfile
import unittest
from pathlib import Path

from reproduce_attention_is_all_you_need.src.training_format import (
    IGNORE_INDEX,
    build_decoder_only_item,
    build_translation_text,
    iter_translation_text_examples,
    load_gpt2_translation_tokenizer,
    read_parallel_tsv,
    tokenize_option_b_example,
    write_tokenized_examples,
    write_translation_text_examples,
)


class WordTokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def encode(self, text: str, **_: object) -> list[int]:
        ids = []
        for token in text.split():
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab) + 1
            ids.append(self.vocab[token])
        return ids


class NonPrefixTokenizer:
    def encode(self, text: str, **_: object) -> list[int]:
        return [len(text)]


class TrainingFormatTest(unittest.TestCase):
    def test_builds_option_b_text(self) -> None:
        example = build_translation_text(" I love you. ", " Ich liebe dich. ")

        self.assertEqual(example.prompt, "<translate_en_de> I love you. <sep>")
        self.assertEqual(example.target, "Ich liebe dich. <eos>")
        self.assertEqual(
            example.text,
            "<translate_en_de> I love you. <sep> Ich liebe dich. <eos>",
        )
        self.assertEqual(example.label_policy, "target_only_after_sep")

    def test_tokenized_item_masks_prompt_through_sep(self) -> None:
        tokenizer = WordTokenizer()
        item = build_decoder_only_item(
            english="I love you.",
            german="Ich liebe dich.",
            tokenizer=tokenizer,
            block_size=12,
            pad_token_id=0,
        )

        self.assertEqual(item.prompt_length, 5)
        self.assertEqual(item.target_length, 4)
        self.assertEqual(item.labels[: item.prompt_length], [IGNORE_INDEX] * item.prompt_length)
        self.assertEqual(
            item.labels[item.prompt_length : item.prompt_length + item.target_length],
            item.input_ids[item.prompt_length : item.prompt_length + item.target_length],
        )
        self.assertEqual(item.input_ids[-3:], [0, 0, 0])
        self.assertEqual(item.labels[-3:], [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])
        self.assertEqual(item.attention_mask[-3:], [0, 0, 0])

    def test_rejects_too_small_block_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            build_decoder_only_item(
                english="I love you.",
                german="Ich liebe dich.",
                tokenizer=WordTokenizer(),
                block_size=4,
            )

    def test_writer_can_skip_examples_that_expand_past_the_block_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "pairs.tsv"
            output_path = Path(tmpdir) / "tokenized.jsonl"
            input_path.write_text("one two three four\teins zwei drei vier\n", encoding="utf-8")
            count = write_tokenized_examples(
                iter_translation_text_examples(read_parallel_tsv(input_path)),
                output_path,
                WordTokenizer(),
                block_size=4,
                skip_overlength=True,
            )
            self.assertEqual(count, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), "")

    def test_rejects_non_prefix_tokenizer(self) -> None:
        example = build_translation_text("I love you.", "Ich liebe dich.")

        with self.assertRaisesRegex(ValueError, "not a prefix"):
            tokenize_option_b_example(example, NonPrefixTokenizer())

    def test_reads_tsv_and_writes_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            input_path = tmp_path / "pairs.tsv"
            text_path = tmp_path / "formatted.txt"
            tokenized_path = tmp_path / "tokenized.jsonl"
            input_path.write_text("I love you.\tIch liebe dich.\n", encoding="utf-8")

            examples = iter_translation_text_examples(read_parallel_tsv(input_path))
            text_count = write_translation_text_examples(examples, text_path, "text")

            examples = iter_translation_text_examples(read_parallel_tsv(input_path))
            tokenized_count = write_tokenized_examples(
                examples=examples,
                output_path=tokenized_path,
                tokenizer=WordTokenizer(),
                block_size=16,
                pad_token_id=0,
            )

            self.assertEqual(text_count, 1)
            self.assertEqual(tokenized_count, 1)
            self.assertEqual(
                text_path.read_text(encoding="utf-8"),
                "<translate_en_de> I love you. <sep> Ich liebe dich. <eos>\n",
            )
            row = json.loads(tokenized_path.read_text(encoding="utf-8"))
            self.assertEqual(row["label_policy"], "target_only_after_sep")
            self.assertEqual(row["labels"][: row["prompt_length"]], [IGNORE_INDEX] * row["prompt_length"])

    def test_gpt2_tokenizer_adds_translation_special_tokens_when_cached(self) -> None:
        try:
            tokenizer = load_gpt2_translation_tokenizer(local_files_only=True)
        except Exception as exc:
            self.skipTest(f"GPT-2 tokenizer is not cached locally: {exc}")

        example = build_translation_text("I love you.", "Ich liebe dich.")
        item = tokenize_option_b_example(example, tokenizer, block_size=128, pad_token_id=tokenizer.pad_token_id)

        self.assertEqual(tokenizer.pad_token, "<pad>")
        self.assertEqual(tokenizer.eos_token, "<eos>")
        self.assertEqual(tokenizer.convert_tokens_to_ids("<sep>"), item.input_ids[item.prompt_length - 1])
        self.assertEqual(item.labels[: item.prompt_length], [IGNORE_INDEX] * item.prompt_length)


if __name__ == "__main__":
    unittest.main()
