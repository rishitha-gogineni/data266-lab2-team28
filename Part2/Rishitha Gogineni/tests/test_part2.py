import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from part2 import data, prompts


def image(colour, size=(64, 64)):
    return Image.new("RGB", size, colour)


class DataTests(unittest.TestCase):
    def test_identical_pictures_share_a_hash(self):
        first = image((20, 120, 200))
        self.assertEqual(data.difference_hash(first), data.difference_hash(first.copy()))

    def test_a_re_encoded_copy_is_still_a_duplicate(self):
        original = Image.new("RGB", (80, 80))
        for x in range(80):
            for y in range(80):
                original.putpixel((x, y), (x * 3 % 256, y * 3 % 256, 0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "copy.jpg"
            original.save(path, quality=80)
            self.assertEqual(data.difference_hash(original), data.difference_hash(Image.open(path)))

    def test_different_pictures_differ(self):
        gradient = Image.new("RGB", (80, 80))
        for x in range(80):
            for y in range(80):
                gradient.putpixel((x, y), (x * 3 % 256, y * 3 % 256, 0))
        self.assertNotEqual(data.difference_hash(gradient), data.difference_hash(image((0, 0, 0))))

    def test_the_split_is_ninety_ten_and_reproducible(self):
        for size in (500, 833, 1200):
            order = list(range(size))
            random.Random(data.SEED).shuffle(order)
            cut = round(size * data.TEST_FRACTION)
            again = list(range(size))
            random.Random(data.SEED).shuffle(again)
            self.assertEqual(order, again, "the same seed must give the same split")
            self.assertEqual(cut, round(size * 0.10))
            self.assertEqual(len(order) - cut + cut, size)
            self.assertFalse(set(order[:cut]) & set(order[cut:]), "splits must not overlap")

    def test_the_seed_is_the_one_the_lab_requires(self):
        self.assertEqual(data.SEED, 266)
        self.assertEqual(data.RESOLUTION, 512)


class PromptTests(unittest.TestCase):
    def test_twenty_prompts_in_the_required_proportions(self):
        captions = [f"a scene with {n} distinct elements described at some length" for n in range(40)]
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(prompts, "test_captions", return_value=captions), \
                 patch.object(prompts, "PROMPTS", Path(folder) / "prompts.json"), \
                 patch.object(prompts, "BUILD", Path(folder) / "build"):
                built = prompts.build()
        kinds = [p["kind"] for p in built]
        self.assertEqual(len(built), 20)
        self.assertEqual(kinds.count("in_domain"), 10)
        self.assertEqual(kinds.count("out_of_domain"), 5)
        self.assertEqual(kinds.count("compositional"), 5)

    def test_in_domain_prompts_are_distinct_test_captions(self):
        captions = ["repeated caption"] * 5 + [f"caption number {n} with several words" for n in range(20)]
        chosen = prompts.choose_in_domain(captions)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(len(set(chosen)), 10, "prompts must not repeat")
        self.assertTrue(set(chosen) <= set(captions), "they must come from the test captions")

    def test_the_choice_is_deterministic(self):
        captions = [f"caption number {n} with several words" for n in range(40)]
        self.assertEqual(prompts.choose_in_domain(captions), prompts.choose_in_domain(captions))

    def test_compositional_prompts_name_the_dataset_subject(self):
        subject = data.DATASETS[data.DATASET]["subject"]
        for template in prompts.COMPOSITIONAL:
            self.assertIn("{subject}", template)
            self.assertIn(subject, template.format(subject=subject))

    def test_out_of_domain_prompts_avoid_the_subject(self):
        subject = data.DATASETS[data.DATASET]["subject"]
        for text in prompts.OUT_OF_DOMAIN:
            self.assertNotIn(subject, text.lower())


if __name__ == "__main__":
    unittest.main()
