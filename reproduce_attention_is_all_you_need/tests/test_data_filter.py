import tempfile
import unittest
from pathlib import Path

from reproduce_attention_is_all_you_need.src.data_filter import (
    FilterConfig,
    SentencePair,
    decide_pair,
    filter_aligned_files,
    filter_pairs,
    make_pair,
    report_lines,
    write_pairs,
)


class DataFilterTest(unittest.TestCase):
    def test_accepts_short_non_empty_pair(self) -> None:
        pair = make_pair(1, " I love you. ", " Ich liebe dich. ")

        decision = decide_pair(pair, FilterConfig())

        self.assertTrue(decision.keep)
        self.assertEqual(pair.english, "I love you.")
        self.assertEqual(pair.german, "Ich liebe dich.")
        self.assertEqual(pair.english_tokens, 3)
        self.assertEqual(pair.german_tokens, 3)

    def test_rejects_empty_and_too_long_text(self) -> None:
        empty_pair = make_pair(1, "", "Hallo.")
        long_pair = SentencePair(
            line_number=2,
            english=" ".join(["word"] * 65),
            german="kurz",
            english_tokens=65,
            german_tokens=1,
        )

        self.assertIn("empty_english", decide_pair(empty_pair, FilterConfig()).reasons)
        self.assertIn("english_too_long", decide_pair(long_pair, FilterConfig()).reasons)

    def test_rejects_obvious_corruption(self) -> None:
        pair = make_pair(1, "Hello <br> world", "Hallo Welt")

        decision = decide_pair(pair, FilterConfig())

        self.assertFalse(decision.keep)
        self.assertIn("english_html_tag", decision.reasons)

    def test_can_drop_duplicate_pairs(self) -> None:
        pairs = [
            make_pair(1, "Hello.", "Hallo."),
            make_pair(2, "hello.", "hallo."),
        ]

        result = filter_pairs(pairs, FilterConfig(drop_duplicates=True))

        self.assertEqual(len(result.kept_pairs), 1)
        self.assertEqual(result.duplicate_pairs, 1)
        self.assertEqual(result.reason_counts["duplicate_pair"], 1)

    def test_filters_aligned_files_and_reports_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            english_path = tmp_path / "sample.en"
            german_path = tmp_path / "sample.de"
            english_path.write_text("Hello.\n\nThis is fine.\nExtra line.\n", encoding="utf-8")
            german_path.write_text("Hallo.\nLeer.\nDas ist gut.\n", encoding="utf-8")

            result = filter_aligned_files(english_path, german_path, FilterConfig())

        self.assertEqual(result.total_pairs, 4)
        self.assertEqual(len(result.kept_pairs), 2)
        self.assertEqual(result.line_mismatches, 1)
        self.assertEqual(result.reason_counts["empty_english"], 1)
        self.assertEqual(result.reason_counts["line_mismatch"], 1)

    def test_writes_tsv_and_report_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "filtered.tsv"
            result = filter_pairs([make_pair(1, "Hello.", "Hallo.")], FilterConfig())

            write_pairs(result.kept_pairs, output_path, "tsv")
            lines = report_lines(result, "sample")

            self.assertEqual(output_path.read_text(encoding="utf-8"), "Hello.\tHallo.\n")
            self.assertIn("Dataset: sample", lines)
            self.assertIn("Pairs kept: 1", lines)


if __name__ == "__main__":
    unittest.main()
