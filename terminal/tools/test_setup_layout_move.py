"""A checkout in upstream's layout (engine/ and terminal/) finds its engine sources and its data folder, and its first
run carries setup's state over from the checkout's top (move_over_old_layout). No GPU, no download.

    python -m pytest tools/test_setup_layout_move.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_common.paths import find_checkout, find_engine_source, find_strata_folder  # noqa: E402


class FolderTest(unittest.TestCase):
    def test_new_layout(self):
        with tempfile.TemporaryDirectory() as d:
            checkout = Path(d) / "Strata"
            make_new_checkout(checkout)
            self.assertEqual(find_engine_source(checkout / "terminal"), checkout / "engine")
            self.assertEqual(find_strata_folder(checkout / "terminal"), checkout)
            self.assertIsNone(find_checkout(checkout / "terminal"), "no .git: a copy, not a git checkout")
            (checkout / ".git").mkdir()
            self.assertEqual(find_checkout(checkout / "terminal"), checkout)

    def test_old_layout_and_installed_terminal(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "Strata"
            old.mkdir()
            (old / "CMakeLists.txt").write_text("project(strata)\n", encoding="utf-8")
            installed = Path(d) / "terminal"           # an installed Terminal named terminal, with no engine beside it
            installed.mkdir()
            for folder in (old, installed):
                self.assertEqual(find_engine_source(folder), folder)
                self.assertEqual(find_strata_folder(folder), folder)


class MoveOverOldLayoutTest(unittest.TestCase):
    def test_moves_state_and_rewrites_paths_once(self):
        with tempfile.TemporaryDirectory() as d:
            checkout = Path(d) / "Strata"
            make_new_checkout(checkout)
            terminal = checkout / "terminal"
            (checkout / "engine" / "strata-q38.exe").write_bytes(b"old engine")    # what an older setup installed
            (checkout / "models").mkdir()
            (checkout / "third_party" / "llama.cpp").mkdir(parents=True)
            cfg = {"exe": str(checkout / "engine" / "strata-q38.exe"), "tokenizer": str(checkout / "tools" / "t.py"),
                   "model": str(checkout / "models" / "m.gguf")}
            (checkout / "strata-qwen.json").write_text(json.dumps(cfg), encoding="utf-8")
            (checkout / "run-qwen.sh").write_text(f'cd "{checkout}"\nexec "{checkout / ".venv"}/bin/python"\n',
                                                  encoding="utf-8")
            with mock.patch.object(setup, "ROOT", terminal), contextlib.redirect_stdout(io.StringIO()):
                moved = setup.move_over_old_layout()
                again = setup.move_over_old_layout()
            self.assertEqual(again, [])
            self.assertEqual({dst.relative_to(terminal).as_posix() for _, dst in moved},
                             {"strata-qwen.json", "run-qwen.sh", "models", "third_party/llama.cpp",
                              "engine/strata-q38.exe"})
            self.assertTrue((checkout / "engine" / "src").is_dir(), "the engine's sources stay")
            cfg = json.loads((terminal / "strata-qwen.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["exe"], str(terminal / "engine" / "strata-q38.exe"))
            self.assertEqual(cfg["tokenizer"], str(terminal / "tools" / "t.py"))
            self.assertEqual(cfg["model"], str(terminal / "models" / "m.gguf"))
            self.assertIn(str(terminal / ".venv"), (terminal / "run-qwen.sh").read_text(encoding="utf-8"))

    def test_old_layout_moves_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "strata-qwen.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(setup, "ROOT", Path(d) / "inner"):
                self.assertEqual(setup.move_over_old_layout(), [])


def make_new_checkout(checkout: Path) -> None:
    """Writes the bare bones of a checkout in upstream's layout."""
    (checkout / "engine" / "src").mkdir(parents=True)
    (checkout / "engine" / "CMakeLists.txt").write_text("project(strata)\n", encoding="utf-8")
    (checkout / "terminal").mkdir()


if __name__ == "__main__":
    unittest.main()
