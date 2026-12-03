import unittest

from interaction_generation.anchor_v11_data import validate_inventory


def group(key, split, lineage):
    return dict(id=key, split=split, family="brace", lineage=lineage,
                states=[dict(sha256=key+"-0"),dict(sha256=key+"-1")])


class InventoryTests(unittest.TestCase):
    def test_pilot_and_provenance(self):
        complete, counts = validate_inventory([group("a","train","p"),group("b","validation","q")])
        self.assertFalse(complete)
        self.assertEqual(counts["brace"],{"train":1,"validation":1,"blind":0})
        with self.assertRaisesRegex(ValueError, "crossed"):
            validate_inventory([group("a","train","p"),group("b","blind","p")])

    def test_files_cannot_be_counted_twice(self):
        first, second = group("a","train","p"), group("b","train","q")
        second["states"][1]["sha256"] = first["states"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate pose"):
            validate_inventory([first, second])
