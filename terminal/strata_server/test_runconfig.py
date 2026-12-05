"""strata_server/test_runconfig.py - #564: the web page's Settings view of the run config (GET / POST /config), against the
mock engine: only the listed keys change, every other key of the file stays, a bad value changes nothing, and only
Strata's own page may write it (JSON, no foreign Origin, the API key when one is set).

    python -m unittest strata_server.test_runconfig
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from strata_common import user_args
from strata_server import runconfig
from strata_server.frontend import ChatTemplate
from strata_server.server import ByteTokenizer, Service, serve
from strata_common.engine_client import MockEngine

ROOT = Path(__file__).resolve().parents[1]
CFG = {"exe": "engine/strata.exe", "args": ["--pack", "data/packs/q2_0", "--kv", "int8", "--spec-min-p", "0.5"],
       "model_name": "qwen3.8-flash-next-q2_0", "port": 8080, "host": "0.0.0.0", "api_key": "",
       "sampling": {"temperature": 0.7, "presence_penalty": 1.5},
       "mcp_servers": {"files": {"command": "npx", "args": ["-y", "server-filesystem", "."]}},
       "cors_origins": ["http://localhost:3000"]}


class Apply(unittest.TestCase):
    def test_stale_conversation_age_is_saved_independently_of_residency_capacity(self):
        values = runconfig.check_live({"conversation_idle_seconds": 66}, True)
        new, changed = runconfig.apply_live({"args": ["--vram-conversations", "3"]}, values)
        self.assertEqual(new["args"], ["--vram-conversations", "3", "--conversation-idle-seconds", "66"])
        self.assertEqual(changed, ["conversation_idle_seconds"])
        with self.assertRaises(ValueError):
            runconfig.check_live({"conversation_idle_seconds": -1}, True)

    def test_prompt_read_sharing_is_saved_and_takes_whole_numbers(self):
        values = runconfig.check_live({"decode_share_percent": 0, "prompt_turn_ms": 20000}, True)
        new, changed = runconfig.apply_live({"args": []}, values)
        self.assertEqual(new["args"], ["--decode-share-percent", "0", "--prompt-turn-ms", "20000"])
        self.assertEqual(changed, ["decode_share_percent", "prompt_turn_ms"])
        with self.assertRaises(ValueError):
            runconfig.check_live({"prompt_turn_ms": -1}, True)

    def test_prompt_chunk_is_saved_over_the_spelling_the_config_has(self):
        values = runconfig.check_live({"prefill_chunk": 4096}, True)
        new, changed = runconfig.apply_live({"args": ["--prefill", "auto"]}, values)
        self.assertEqual((new["args"], changed), (["--prefill", "4096"], ["prefill_chunk"]))
        self.assertEqual(runconfig.apply_live(new, values)[1], [], "--prefill 4096 holds it already")
        new, _ = runconfig.apply_live({"args": []}, runconfig.check_live({"prefill_chunk": 2048}, True),
                                      {"prefill_chunk": 1024})
        self.assertEqual(new["args"], ["--prefill-chunk", "2048"])

    def test_prompt_chunk_save_removes_duplicate_aliases_and_keeps_user_changes(self):
        for args in (["--prefill", "4096", "--prefill-chunk", "8192"],
                     ["--prefill-chunk", "8192", "--prefill", "4096"],
                     ["--prefill", "4096", "--prefill", "8192"],
                     ["--chunk", "8192", "--prefill", "4096"]):
            with self.subTest(args=args):
                cfg = {"args": [*args, "--rows", "4"], "args_written": [*args, "--rows", "2"],
                       "user_args": ["--prefill-chunk", "8192"]}
                new, changed = runconfig.apply_live(cfg, {"prefill_chunk": 2048})
                self.assertEqual(changed, ["prefill_chunk"])
                self.assertEqual(new["args"], ["--prefill", "2048", "--rows", "4"])
                self.assertEqual(new["user_args"], ["--rows", "4", "--prefill", "2048"])
                self.assertEqual(new["args_written"], new["args"])
                self.assertEqual(runconfig._arg(new, "--prefill-chunk"), 2048)
                self.assertEqual(runconfig.apply_live(new, {"prefill_chunk": 2048})[1], [])
                self.assertEqual(user_args.merge(["--prefill", "auto"], new["user_args"]),
                                 ["--rows", "4", "--prefill", "2048"])

    def test_batch_groups_are_live_and_saved_with_0_for_auto(self):
        values = runconfig.check_live({"batch_groups": 0}, True)
        new, changed = runconfig.apply_live({"args": ["--batch-groups", "auto"]}, values)
        self.assertEqual((new["args"], changed), (["--batch-groups", "0"], ["batch_groups"]))
        with self.assertRaises(ValueError):
            runconfig.check_live({"batch_groups": -1}, True)

    def test_expert_and_draft_tunings_are_live_and_saved_as_their_flags(self):
        values = runconfig.check_live({"draft_confidence_pct": 40, "draft_cumulative_pct": 15, "expert_half_life": 50,
                                       "copy_back": "off", "route_prior_pct": 348}, True)
        new, changed = runconfig.apply_live({"args": ["--copy-back", "auto"]}, values)
        self.assertEqual(new["args"], ["--copy-back", "off", "--draft-confidence-pct", "40",
                                       "--draft-cumulative-pct", "15", "--expert-half-life", "50",
                                       "--route-prior-pct", "348"])
        self.assertEqual(len(changed), 5)
        for bad in ({"route_tail_skip": 0}, {"draft_confidence_pct": 101}, {"copy_back": True},
                    {"copy_back": "sometimes"}, {"expert_half_life": -1}, {"expert_half_life": 2147483648},
                    {"route_prior_pct": 10001}):
            with self.assertRaises(ValueError):
                runconfig.check_live(bad, True)

    def test_expert_skip_hacks_are_live_and_saved_as_their_flags(self):
        values = runconfig.check_live({"expert_skip_hack": 3, "expert_drop_pct_hack": 5, "disk_skip_hack": 2}, True)
        new, changed = runconfig.apply_live({"args": ["--route-tail-skip", "7"]}, values)
        self.assertEqual(new["args"], ["--expert-skip-hack", "3", "--expert-drop-pct-hack", "5",
                                       "--disk-skip-hack", "2"])   # (the older spelling gives way)
        self.assertEqual(len(changed), 3)
        for bad in ({"expert_drop_pct_hack": 101}, {"disk_skip_hack": -1}):
            with self.assertRaises(ValueError):
                runconfig.check_live(bad, True)

    def test_expert_skip_hack_takes_minus_r_as_route_tail_skip_r(self):
        self.assertEqual(runconfig.check_live({"expert_skip_hack": -7}, True), {"expert_skip_hack": -7})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-x.json"
            path.write_text(json.dumps({"args": ["--route-tail-skip", "9"]}), encoding="utf-8")
            self.assertEqual(runconfig.read_live_defaults(path)["expert_skip_hack"], -9)

    def test_step_profile_and_adapt_overlap_are_switches_saved_as_on_or_off(self):
        for key, flag in (("step_profile", "--step-profile"), ("adapt_overlap", "--adapt-overlap")):
            with self.subTest(key):
                new, changed = runconfig.apply_live({"args": [flag, "1"]}, runconfig.check_live({key: False}, True))
                self.assertEqual((new["args"], changed), ([flag, "off"], [key]))

    def test_saving_conversations_on_shutdown_is_a_switch_saved_as_on_or_off(self):
        values = runconfig.check_live({"save_on_shutdown": True}, True)
        new, changed = runconfig.apply_live({"args": []}, values)
        self.assertEqual(new["args"], ["--save-on-shutdown", "on"])
        self.assertEqual(changed, ["save_on_shutdown"])
        with self.assertRaises(ValueError):
            runconfig.check_live({"save_on_shutdown": 1}, True)

    def test_the_reserve_is_live_and_saved_as_the_flag_both_new_engines_take(self):
        values = runconfig.check_live({"vram_reserve_mib": 1024}, True)
        new, changed = runconfig.apply_live({"args": ["--vram-reserve-mib", "700"]}, values)
        self.assertEqual((new["args"], changed), (["--vram-reserve-mib", "1024"], ["vram_reserve_mib"]))
        self.assertEqual(runconfig.read_live_defaults(None)["vram_reserve_mib"], None)
        with self.assertRaises(ValueError):
            runconfig.check_live({"vram_reserve_mib": -1}, True)
        with self.assertRaises(ValueError):                              # the Settings view leaves it to the panel
            runconfig.apply(CFG, {"vram_reserve_mib": 2048})

    def test_saving_the_reserve_replaces_its_deepseek_alias(self):
        cfg = {"args": ["--vram-reserve-mib", "700", "--reserve-mib", "600"],
               "user_args": ["--reserve-mib", "600"]}
        self.assertEqual(runconfig._arg(cfg, "--vram-reserve-mib"), 600)
        new, changed = runconfig.apply_live(cfg, {"vram_reserve_mib": 1024})
        self.assertEqual(changed, ["vram_reserve_mib"])
        self.assertEqual(new["args"], ["--vram-reserve-mib", "1024"])
        self.assertEqual(new["user_args"], ["--vram-reserve-mib", "1024"])
        self.assertEqual(runconfig._arg(new, "--vram-reserve-mib"), 1024)

    def test_shared_memory_holds_for_one_change_and_is_never_saved(self):
        values = runconfig.check_live({"memory_mib.gpu0": 30720, "shared_memory": True}, True, ["memory_mib.gpu0"])
        self.assertEqual(values, {"memory_mib.gpu0": 30720, "shared_memory": "on"})
        new, changed = runconfig.apply_live({"args": []}, values, {"memory_mib.gpu0": 30208})
        self.assertEqual((new["args"], changed), (["--gpu-mib", "30720"], ["memory_mib.gpu0"]))
    def test_draft_rule_is_saved_as_its_text_and_refuses_other_words(self):
        values = runconfig.check_live({"draft_rule": "top-90"}, True)
        new, changed = runconfig.apply_live({"args": ["--draft-rule", "exact"]}, values)
        self.assertEqual(new["args"], ["--draft-rule", "top-90"])
        self.assertEqual(changed, ["draft_rule"])
        for name in ("exact", "speculative", "typical", "lower-temperature", "top-1", "top-99"):
            self.assertEqual(runconfig.check_live({"draft_rule": name}, False), {"draft_rule": name})
        for bad in ("top-0", "top-100", "top-05", "Exact", "", 90, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runconfig.check_live({"draft_rule": bad}, False)

    def test_live_residency_default_survives_a_restart_without_changing_concurrency(self):
        values = runconfig.check_live({"vram_conversations": 3}, True)
        new, changed = runconfig.apply_live({"args": ["--concurrent", "2"]}, values)
        self.assertEqual(new["args"], ["--concurrent", "2", "--vram-conversations", "3"])
        self.assertEqual(changed, ["vram_conversations"])
        with self.assertRaises(ValueError):
            runconfig.check_live({"vram_conversations": 0}, True)

    def test_live_token_defaults_keep_the_loaded_capacity_separate(self):
        cfg = {"args": ["--max-context", "204800", "--tokens-max", "401000"]}
        values = runconfig.check_live({"context": 180000, "tokens_max": 350000}, True)
        new, changed = runconfig.apply_live(cfg, values)
        self.assertEqual(changed, ["context", "tokens_max"])
        self.assertEqual(new["args"], ["--max-context", "204800", "--tokens-max", "350000",
                                       "--conversation-tokens", "180000"])
        self.assertEqual(cfg["args"], ["--max-context", "204800", "--tokens-max", "401000"])
        self.assertEqual(runconfig._arg(new, "--conversation-tokens"), 180000)

    def test_only_the_named_keys_change(self):
        new, changed = runconfig.apply(CFG, {"sampling.top_p": 0.95, "reasoning_budget_tokens": 4096,
                                             "aliases": "qwen, local", "lazy_load": True})
        self.assertEqual(changed, ["sampling.top_p", "reasoning_budget_tokens", "aliases", "lazy_load"])
        self.assertEqual(new["sampling"], {"temperature": 0.7, "presence_penalty": 1.5, "top_p": 0.95})
        self.assertEqual(new["args"], CFG["args"])
        self.assertEqual(new["aliases"], ["qwen", "local"])
        for k in ("exe", "model_name", "port", "host", "api_key", "mcp_servers", "cors_origins"):
            self.assertEqual(new[k], CFG[k], k)
        self.assertEqual(CFG["sampling"], {"temperature": 0.7, "presence_penalty": 1.5})   # the input is left alone

    def test_null_is_the_default_again(self):
        cfg, _ = runconfig.apply(CFG, {"reasoning_budget_tokens": 2048, "fit_max_tokens": True})
        new, changed = runconfig.apply(cfg, {"reasoning_budget_tokens": None, "fit_max_tokens": None,
                                             "sampling.temperature": None, "idle_unload_s": None})
        self.assertEqual(changed, ["reasoning_budget_tokens", "fit_max_tokens", "sampling.temperature"])
        self.assertNotIn("reasoning_budget_tokens", new)
        self.assertNotIn("fit_max_tokens", new)
        self.assertEqual(new["sampling"], {"presence_penalty": 1.5})
        new, _ = runconfig.apply({"sampling": {"top_k": 20}}, {"sampling.top_k": None})
        self.assertNotIn("sampling", new)                                 # an empty block goes

    def test_refused(self):
        for changes in ({"api_key": "x"}, {"host": "0.0.0.0"}, {"mcp_servers": {}}, {"before_load": "calc.exe"},
                        {"args": []}, {"exe": "evil.exe"}, {"trusted_origins": ["*"]}, {"allowed_hosts": ["*"]},
                        {"sampling.temperature": -1}, {"sampling.top_p": 0}, {"sampling.top_k": 65},
                        {"sampling.min_p": 2}, {"reasoning_budget_tokens": 1.5}, {"fit_max_tokens": "yes"},
                        {"effort_position": "middle"}, {"reasoning_budget_tokens": -5}, {"idle_unload_s": True},
                        {"aliases": [1]}, {}, None, ["x"]):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runconfig.apply(CFG, changes)
        with self.assertRaises(ValueError):                              # one bad value: nothing is applied
            runconfig.apply(CFG, {"fit_max_tokens": True, "sampling.top_k": 0})
        with self.assertRaises(ValueError):
            runconfig.apply({**CFG, "vision": {"gpu": True}}, {"lazy_load": True})

    def test_view(self):
        v = runconfig.view({**CFG, "args": CFG["args"] + ["--vram-reserve-mib", "1500"]}, "x/strata-q2_0.json")
        self.assertEqual(v["file"], "strata-q2_0.json")
        got = {k["key"]: k for k in v["keys"]}
        self.assertEqual(got["sampling.temperature"]["value"], 0.7)
        self.assertNotIn("vram_reserve_mib", got)                        # the Memory panel's (LIVE_FLAGS)
        self.assertIsNone(got["fit_max_tokens"]["value"])
        self.assertEqual(got["anthropic_thinking"]["choices"], ["model", "on_request"])
        self.assertNotIn("api_key", got)
        self.assertNotIn("mcp_servers", got)


class Http(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "strata-q2_0.json"
        self.path.write_text(json.dumps(CFG, indent=1), encoding="utf-8")
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(ROOT / "strata_server/chat_template.jinja"))
        self.svc.config_path = str(self.path)
        self.httpd = serve(self.svc, port=0)
        self.host = f"127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def call(self, method, body=None, headers=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(f"http://{self.host}/config", method=method, headers=h,
                                     data=None if body is None else (body if isinstance(body, bytes)
                                                                     else json.dumps(body).encode()))
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_read_and_write_from_the_page(self):
        status, v = self.call("GET")
        self.assertEqual(status, 200, v)
        self.assertEqual({k["key"]: k["value"] for k in v["keys"]}["sampling.temperature"], 0.7)
        with contextlib.redirect_stdout(io.StringIO()):
            status, v = self.call("POST", {"set": {"sampling.temperature": 1.0, "open_browser": False}},
                                  {"Origin": f"http://{self.host}"})
        self.assertEqual(status, 200, v)
        self.assertEqual(v["changed"], ["sampling.temperature", "open_browser"])
        cfg = self.saved()
        self.assertEqual(cfg["sampling"]["temperature"], 1.0)
        self.assertIs(cfg["open_browser"], False)
        for k in ("mcp_servers", "cors_origins", "host", "args", "exe"):
            self.assertEqual(cfg[k], CFG[k], k)
        self.assertEqual(json.loads((self.path.parent / "strata-q2_0.json.bak").read_text(encoding="utf-8")), CFG)
        status, v = self.call("POST", {"set": {"open_browser": False}})   # no Origin (a script on this PC): allowed
        self.assertEqual((status, v["changed"]), (200, []))

    def test_only_from_strata_s_own_page(self):
        before = self.path.read_bytes()
        status, _ = self.call("POST", {"set": {"fit_max_tokens": True}}, {"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        status, _ = self.call("POST", b'{"set": {"fit_max_tokens": true}}', {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        for body in ({"set": {"api_key": ""}}, {"set": {"mcp_servers": {"x": {"command": "calc"}}}},
                     {"set": {"sampling.top_k": 0}}, {"nothing": 1}, b"not json"):
            status, b = self.call("POST", body, {"Origin": f"http://{self.host}"})
            self.assertEqual(status, 400, (body, b))
        self.assertEqual(self.path.read_bytes(), before)                 # nothing was written
        self.assertFalse((self.path.parent / "strata-q2_0.json.bak").exists())

    def test_the_api_key(self):
        self.svc.api_key = "secret"
        self.assertEqual(self.call("GET")[0], 401)
        self.assertEqual(self.call("POST", {"set": {"fit_max_tokens": True}})[0], 401)
        with contextlib.redirect_stdout(io.StringIO()):
            status, _ = self.call("POST", {"set": {"fit_max_tokens": True}}, {"Authorization": "Bearer secret"})
        self.assertEqual(status, 200)
        self.assertIs(self.saved()["fit_max_tokens"], True)

    def test_without_a_run_config(self):
        self.svc.config_path = None
        self.assertEqual(self.call("GET")[0], 404)
        self.assertEqual(self.call("POST", {"set": {"fit_max_tokens": True}})[0], 404)

    def test_the_page_has_the_view(self):
        web = ROOT / "strata_server" / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("cfg-card", "cfg-form", "cfg-save", "cfg-msg"):
            self.assertIn(f'id="{el}"', html)
        self.assertIn('fetch("config", {method: "POST", headers: headers(true)', js)


if __name__ == "__main__":
    unittest.main()
