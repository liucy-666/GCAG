"""Protocol D6: the offline evaluation package must not import lsda_gca."""

from __future__ import annotations

import unittest
from pathlib import Path

from offline_eval import independence
from tmpdirs import cleanup_tmpdir, make_tmpdir


class IndependenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("independence_")

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_package_is_clean(self):
        self.assertEqual(independence.find_violations(), [])
        self.assertEqual(independence.check(), [])
        self.assertEqual(independence.main([]), 0)

    def test_forbidden_direct_and_from_imports_are_detected(self):
        root = self.tmp / "build" / "bad_pkg"
        root.mkdir(parents=True)
        (root / "alpha.py").write_text(
            "from lsda_gca import model\n", encoding="utf-8"
        )
        (root / "beta.py").write_text(
            "def f():\n    import lsda_gca.util\n    return True\n", encoding="utf-8"
        )
        (root / "gamma.py").write_text(
            "from lsda_gca.sub.mod import thing\n", encoding="utf-8"
        )
        violations = independence.find_violations(root)
        modules = {str(v["module"]) for v in violations}
        self.assertIn("lsda_gca", modules)
        self.assertIn("lsda_gca.util", modules)
        self.assertIn("lsda_gca.sub.mod", modules)
        messages = independence.check(root)
        self.assertEqual(len(messages), 3)
        self.assertTrue(all("forbidden import" in message for message in messages))
        self.assertEqual(independence.main([str(root)]), 1)

    def test_mentions_and_comments_are_not_imports(self):
        root = self.tmp / "clean_pkg"
        root.mkdir()
        (root / "ok.py").write_text(
            'NAME = "lsda_gca"\n'
            "# we deliberately do not import lsda_gca here\n"
            "from . import sibling\n"
            "import json\n",
            encoding="utf-8",
        )
        self.assertEqual(independence.find_violations(root), [])
        self.assertEqual(independence.main([str(root)]), 0)

    def test_syntax_error_is_reported(self):
        root = self.tmp / "broken_pkg"
        root.mkdir()
        (root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
        violations = independence.find_violations(root)
        self.assertEqual(len(violations), 1)
        self.assertIn("syntax error", str(violations[0]["reason"]))
        self.assertEqual(independence.main([str(root)]), 1)

    def test_missing_path_exit_code(self):
        self.assertEqual(independence.main([str(self.tmp / "nope")]), 2)

    def test_single_file_scan(self):
        path = self.tmp / "one.py"
        path.write_text("import lsda_gca\n", encoding="utf-8")
        self.assertEqual(len(independence.find_violations(path)), 1)


if __name__ == "__main__":
    unittest.main()
