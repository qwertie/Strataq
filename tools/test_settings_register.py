"""The settings register must list exactly the STRATA_* and DS4_* settings the engine reads (tools/settings_register.py, data/settings-register.json).

Fails when
  * the engine reads a setting that is not in the register (add it: python tools/settings_register.py, then set its status);
  * the register lists a setting that no engine code reads, unless its status is "retired" and it names the version in "retired_in";
  * an entry has no status, an unknown status, or a retire-candidate / unsure entry without a note that cites its evidence;
  * src/common/settings_names.inc, the engine's table of known names, is not in step with the register;
  * one name is read through strata::settings() as two kinds of value, or with two different defaults.

Run:  python -m unittest tools.test_settings_register   (or pytest tools/test_settings_register.py)
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr   # noqa: E402


def _register():
    return json.loads(sr.REGISTER.read_text(encoding="utf-8"))["settings"]


class SettingsRegister(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sr.engine_names()
        cls.entries = _register()
        cls.registered = {e["name"] for e in cls.entries}

    def test_engine_reads_nothing_unregistered(self):
        missing = sorted(self.engine - self.registered)
        self.assertEqual(missing, [], "the engine reads settings that are not in data/settings-register.json "
                                      "(run python tools/settings_register.py and give each a status): " + ", ".join(missing[:20]))

    def test_register_has_no_orphans(self):
        retired = {e["name"] for e in self.entries if e.get("status") == "retired" and e.get("retired_in")}
        orphans = sorted(self.registered - self.engine - retired)
        self.assertEqual(orphans, [], "listed in the register but read by no engine code (remove them, or mark them "
                                      "status=retired with retired_in=<version>): " + ", ".join(orphans[:20]))

    def test_names_are_unique_and_sorted(self):
        names = [e["name"] for e in self.entries]
        self.assertEqual(names, sorted(set(names)))

    def test_every_entry_has_a_valid_status(self):
        bad = [e["name"] for e in self.entries if e.get("status") not in sr.STATUSES]
        self.assertEqual(bad, [], "entries without a valid status: " + ", ".join(bad[:20]))

    def test_judgement_entries_cite_evidence(self):
        bad = [e["name"] for e in self.entries
               if e.get("status") in ("retire-candidate", "unsure", "rollback") and not str(e.get("note", "")).strip()]
        self.assertEqual(bad, [], "retire-candidate, unsure and rollback entries need a note with the evidence: " + ", ".join(bad[:20]))

    def test_retire_candidates_cite_a_file_and_line(self):
        bad = [e["name"] for e in self.entries
               if e.get("status") == "retire-candidate" and not re.search(r"[\w./\\-]+\.\w+:\d+", str(e.get("note", "")))]
        self.assertEqual(bad, [], "retire-candidate notes must cite file:line: " + ", ".join(bad[:20]))

    def test_retired_entries_name_a_version(self):
        bad = [e["name"] for e in self.entries if e.get("status") == "retired" and not e.get("retired_in")]
        self.assertEqual(bad, [], "retired entries need retired_in: " + ", ".join(bad))

    def test_names_table_is_in_step(self):
        self.assertEqual(sr.NAMES_INC.read_text(encoding="utf-8"), sr.render_names_inc(self.registered),
                         "src/common/settings_names.inc is stale: run python tools/settings_register.py")

    def test_one_kind_and_default_per_name(self):
        reads, _ = sr.scan_engine()
        bad = []
        for name, sites in sorted(reads.items()):
            # a text read beside a typed one is allowed: a keyword checked first, or the raw value in a message
            typed = [s for s in sites if s["fn"] in sr.SETTINGS_KINDS and s["fn"] != "text"]
            kinds = {s["parse"] for s in typed}
            defaults = {re.sub(r"\s+", "", s["code_default"]) for s in typed
                        if s["fn"] != "tri" and s["code_default"] is not None}
            if len(kinds) > 1 or len(defaults) > 1:
                bad.append(f"{name}: " + ", ".join(f'{s["file"]}:{s["line"]} {s["fn"]} {s["code_default"]}'
                                                  for s in typed))
        self.assertEqual(bad, [], "settings read as two kinds or with two defaults:\n" + "\n".join(bad))

    def test_conflicts_are_found(self):
        def sites(*reads):
            return [{"file": "example.cpp", "line": 1, "fn": fn, "parse": sr.SETTINGS_KINDS[fn], "code_default": d}
                    for fn, d in reads]
        for reads in ((("int_or", "1"), ("is_on", "false")), (("int_or", "1"), ("int_or", "2"))):
            with patch.object(sr, "scan_engine", return_value=({"STRATA_EXAMPLE": sites(*reads)}, {})):
                with self.assertRaises(AssertionError):
                    self.test_one_kind_and_default_per_name()
        with patch.object(sr, "scan_engine", return_value=({"STRATA_EXAMPLE": sites(("text", None), ("int_or", "1"))}, {})):
            self.test_one_kind_and_default_per_name()

    def test_scan_sees_multiline_and_pointer_calls(self):
        source = ['s->int_or(', '    "DS4_EXAMPLE",', '    std::max(1, 2));',
                  's->set("DS4_WRITTEN", "1");', 's.unset("DS4_REMOVED");',
                  '// s.int_or("DS4_COMMENT", 1);']
        with patch.object(sr, "_files", return_value=[sr.ROOT / "example.cpp"]), \
                patch.object(sr, "_read_lines", return_value=source):
            reads, writes = sr.scan_engine()
        self.assertEqual(set(reads), {"DS4_EXAMPLE"})
        self.assertEqual(reads["DS4_EXAMPLE"][0]["code_default"], "std::max(1, 2)")
        self.assertEqual(reads["DS4_EXAMPLE"][0]["fn"], "int_or")
        self.assertEqual(set(writes), {"DS4_WRITTEN", "DS4_REMOVED"})

    def test_hex_defaults_keep_their_digits(self):
        self.assertEqual(sr._analyze_settings_read("int_or", "0xffU")[2], "0xff")

    def test_scan_sees_the_known_shapes(self):
        # guards the scanner itself: a plain getenv, a helper, and an off-switch
        self.assertIn("STRATA_HIPBLASLT_TUNING", self.engine)
        self.assertIn("STRATA_KVA", self.engine)
        self.assertGreater(len(self.engine), 400)


if __name__ == "__main__":
    unittest.main()
