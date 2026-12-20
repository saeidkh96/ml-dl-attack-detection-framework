"""Small offline checks for CSV construction and paired evaluation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from build_dataset import build_merged_dataset
from McNemar_Test import paired_table


class MergeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "source"
        self.raw.mkdir()
        self.output = self.root / "reports" / "new" / "merged.csv"

    def test_custom_path_and_mixed_input_encodings(self):
        (self.raw / "a.csv").write_text(
            " TCP Stream , Label \n1,نمونه\n", encoding="utf-8-sig"
        )
        (self.raw / "B.csv").write_text("TCP Stream,info\n2,café\n", encoding="latin1")
        build_merged_dataset(self.raw, self.output)
        result = pd.read_csv(self.output).sort_values("TCP Stream", ignore_index=True)
        self.assertEqual(result["label"].tolist(), ["نمونه", "b"])
        self.assertEqual(result["TCP Stream"].tolist(), [1, 2])
        self.assertEqual(result.loc[1, "info"], "café")

    def test_force_does_not_read_its_own_output(self):
        raw = self.raw / "A.csv"
        raw.write_text("value\n1\n", encoding="utf-8")
        merged = self.raw / "merged.csv"
        build_merged_dataset(self.raw, merged)
        raw.write_text("value\n2\n", encoding="utf-8")
        build_merged_dataset(self.raw, merged)
        self.assertEqual(pd.read_csv(merged)["value"].tolist(), [1])
        build_merged_dataset(self.raw, merged, force=True)
        self.assertEqual(pd.read_csv(merged)["value"].tolist(), [2])

    def test_invalid_source_does_not_replace_previous_merge(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_text("previous", encoding="utf-8")
        for source in ["label,target\nx,y\n", "label,value\n,1\n", "label,value\n"]:
            with self.subTest(source=source):
                (self.raw / "a.csv").write_text(source, encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_merged_dataset(self.raw, self.output, force=True)
                self.assertEqual(self.output.read_text(encoding="utf-8"), "previous")

    def test_interrupted_write_keeps_previous_file(self):
        (self.raw / "a.csv").write_text("value\n1\n", encoding="utf-8")
        self.output.parent.mkdir(parents=True)
        self.output.write_text("previous", encoding="utf-8")
        with (
            patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")),
            self.assertRaises(OSError),
        ):
            build_merged_dataset(self.raw, self.output, force=True)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])


class PairTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "model": ["a", "a", "a", "b", "b", "b"],
                "sample_id": [20, 10, 30, 30, 20, 10],
                "true_label": ["x", "y", "x", "x", "x", "y"],
                "pred_label": ["x", "y", "y", "y", "x", "x"],
            }
        )

    def test_reordered_predictions_are_paired_by_id(self):
        self.assertEqual(paired_table(self.frame, "a", "b"), [[1, 1], [0, 1]])

    def test_different_sample_sets_of_same_length_fail(self):
        self.frame.loc[3, "sample_id"] = 31
        with self.assertRaisesRegex(ValueError, "different samples"):
            paired_table(self.frame, "a", "b")

    def test_duplicate_ids_fail(self):
        self.frame.loc[3, "sample_id"] = 20
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_table(self.frame, "a", "b")

    def test_mismatched_ground_truth_fails(self):
        self.frame.loc[4, "true_label"] = "y"
        with self.assertRaisesRegex(ValueError, "Ground-truth"):
            paired_table(self.frame, "a", "b")

    def test_old_export_requires_rescoring(self):
        with self.assertRaisesRegex(ValueError, "Re-run"):
            paired_table(self.frame.drop(columns="sample_id"), "a", "b")


if __name__ == "__main__":
    unittest.main()
