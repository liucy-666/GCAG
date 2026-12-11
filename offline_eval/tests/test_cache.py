"""Unit tests for the k=1 judge cache (key composition + on-disk store)."""

from __future__ import annotations

import unittest
from pathlib import Path

from offline_eval.cache import (
    JudgeCache,
    entries_by_image_item,
    load_entries_any,
    locate_entries,
    make_cache_key,
)
from tmpdirs import cleanup_tmpdir, make_tmpdir


class CacheKeyTests(unittest.TestCase):
    def test_key_is_deterministic_and_sensitive(self):
        base = make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P1/E/color/0")
        self.assertEqual(len(base), 64)
        self.assertEqual(base, make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P1/E/color/0"))
        for changed in (
            make_cache_key("d" * 64, "b" * 64, "c" * 64, "png1024", "P1/E/color/0"),
            make_cache_key("a" * 64, "d" * 64, "c" * 64, "png1024", "P1/E/color/0"),
            make_cache_key("a" * 64, "b" * 64, "d" * 64, "png1024", "P1/E/color/0"),
            make_cache_key("a" * 64, "b" * 64, "c" * 64, "jpg1024", "P1/E/color/0"),
            make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P1/E/material/0"),
        ):
            self.assertNotEqual(base, changed)


class JudgeCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("cache_")
        self.root = Path(self.tmp) / "judge"
        self.cache = JudgeCache(self.root)

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def _entry(self, key, item_id="P0001/Baju/color/0", image_sha="f" * 64):
        return {"key": key, "item_id": item_id, "p_id": "P0001", "image_sha": image_sha, "status": "ok"}

    def test_put_get_has_and_count(self):
        key = make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P0001/Baju/color/0")
        self.assertFalse(self.cache.has(key))
        self.assertIsNone(self.cache.get(key))
        path = self.cache.put(self._entry(key))
        self.assertTrue(path.exists())
        self.assertTrue(self.cache.has(key))
        self.assertEqual(self.cache.get(key)["item_id"], "P0001/Baju/color/0")
        self.assertEqual(self.cache.count(), 1)
        self.assertEqual(len(self.cache.load_all()), 1)
        self.assertEqual(len(list(self.cache.iter_entries())), 1)

    def test_put_requires_key(self):
        with self.assertRaises(ValueError):
            self.cache.put({"item_id": "x"})

    def test_image_summaries(self):
        sha = "e" * 64
        self.cache.put_image_summary(sha, {"sha256": sha, "prepared_bytes": 10})
        path = self.cache.image_path(sha)
        self.assertTrue(path.exists())
        summaries = list(self.cache.iter_image_summaries())
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["sha256"], sha)

    def test_locate_entries_and_load_entries_any(self):
        self.assertEqual(locate_entries(self.root), self.root / "entries")
        self.assertEqual(locate_entries(self.root / "entries"), self.root / "entries")
        key = make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P0001/Baju/color/0")
        self.cache.put(self._entry(key))
        loaded = load_entries_any(self.root)
        self.assertIn(key, loaded)

    def test_entries_by_image_item(self):
        key1 = make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P0001/Baju/color/0")
        key2 = make_cache_key("a" * 64, "b" * 64, "c" * 64, "png1024", "P0001/Baju/material/0")
        mapping = entries_by_image_item(
            {
                key1: self._entry(key1),
                key2: self._entry(key2, item_id="P0001/Baju/material/0"),
            }
        )
        self.assertIn(("f" * 64, "P0001/Baju/color/0"), mapping)
        self.assertIn(("f" * 64, "P0001/Baju/material/0"), mapping)


if __name__ == "__main__":
    unittest.main()
