import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from ml.dataset import CLASSES, SPLITS, Record, group_records, prepare


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "raw"

    def add_image(self, country, stem, seed, objects="", annotation=True):
        train = self.source / "RDD2022" / country / "train"
        images = train / "images"
        labels = train / "annotations" / "xmls"
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        path = images / f"{stem}.png"
        rng = random.Random(seed)
        image = Image.frombytes("L", (90, 80), rng.randbytes(90 * 80))
        image.save(path)
        if annotation:
            (labels / f"{stem}.xml").write_text(
                f"<annotation><filename>{path.name}</filename>"
                f"<size><width>90</width><height>80</height></size>{objects}</annotation>",
                encoding="utf-8",
            )
        return path

    @staticmethod
    def box(code, xmax=45):
        return (
            f"<object><name>{code}</name><bndbox><xmin>9</xmin><ymin>8</ymin>"
            f"<xmax>{xmax}</xmax><ymax>40</ymax></bndbox></object>"
        )

    def test_audit_conversion_grouping_and_repeatability(self):
        for number in range(35):
            country = "Japan" if number % 2 else "India"
            self.add_image(country, f"clip{number:02d}_0001", number,
                           self.box(CLASSES[number % len(CLASSES)]))
        first = self.add_image("Japan", "block_0020", 60, self.box("D00", xmax=45))
        duplicate = self.add_image("India", "duplicate_0001", 61, self.box("D00"))
        shutil.copyfile(first, duplicate)
        self.add_image("Japan", "block_0021", 62, self.box("D10"))
        self.add_image("Japan", "confirmed_negative", 63)
        self.add_image("Japan", "missing_label", 64, annotation=False)
        self.add_image("Japan", "bad_box", 65, self.box("D40", xmax=100))
        self.add_image("Japan", "extra_only", 66, self.box("D43"))
        challenge_test = self.source / "RDD2022" / "Japan" / "test" / "images"
        challenge_test.mkdir(parents=True)
        shutil.copyfile(first, challenge_test / "unlabeled.png")

        output = self.root / "prepared"
        output.mkdir()
        audit = prepare(self.source, output)
        first_manifest = json.loads((output / "manifest.json").read_text())
        records = {Path(row["source"]).stem: row for row in first_manifest["images"]}
        self.assertEqual(set(audit["splits"]), set(SPLITS))
        self.assertTrue(all(not missing for missing in audit["missing_classes"].values()))
        self.assertEqual(audit["exclusion_counts"], {
            "missing_annotation": 1, "out_of_bounds_or_degenerate_box": 1, "out_of_scope_only": 1,
        })
        self.assertEqual(audit["ignored_class_counts"], {"D43": 1})

        block = records["block_0020"]
        self.assertEqual(block["split"], records["block_0021"]["split"])
        self.assertEqual(block["group"], records["duplicate_0001"]["group"])
        self.assertEqual(audit["grouping"]["exact_duplicate_sets"], 1)
        self.assertEqual((output / block["label"]).read_text(), "0 0.3 0.3 0.4 0.4\n")
        self.assertEqual((output / records["confirmed_negative"]["label"]).read_text(), "")
        self.assertTrue((output / block["image"]).is_file())
        self.assertNotIn("missing_label", records)
        self.assertNotIn("unlabeled", records)
        self.assertEqual(
            (output / "data.yaml").read_text(),
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: D00\n  1: D10\n  2: D20\n  3: D40\n",
        )
        relocated = self.root / "relocated"
        output.rename(relocated)
        self.assertTrue((relocated / block["image"]).is_file())

        repeated = self.root / "repeated"
        prepare(self.source, repeated)
        self.assertEqual(first_manifest, json.loads((repeated / "manifest.json").read_text()))
        with self.assertRaisesRegex(ValueError, "already contains data"):
            prepare(self.source, relocated)

    def test_near_duplicate_hashes_group_even_across_collections(self):
        def record(index, fingerprint):
            return Record(
                source=f"{index}/sample.png", annotation=f"{index}/sample.xml",
                collection=str(index), country="Japan", width=90, height=80, boxes=(),
                sha256=str(index), visual_hash=fingerprint,
            )

        records = [record(0, 0), record(1, 0b111), record(2, 0b111111111)]
        self.assertEqual(group_records(records), {0: [0, 1], 2: [2]})


if __name__ == "__main__":
    unittest.main()
