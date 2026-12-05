"""Tests for tools/model_parity.py's choice of experts and its comparisons, without an engine."""
from __future__ import annotations

import os
import sys
import copy
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_parity as mp  # noqa: E402

EXPERTS = {(layer, expert) for layer in range(48) for expert in range(0, 512, 3)}


def test_mixed_shares_are_complementary_halves_with_one_sided_layers():
    gpu80, whole80 = mp.choose_gpu_experts(EXPERTS, 0.8, seed=1)
    gpu20, whole20 = mp.choose_gpu_experts(EXPERTS, 0.2, seed=1)
    assert gpu80 | gpu20 == EXPERTS and not gpu80 & gpu20
    assert whole80 and not whole20 and all((l, x) in gpu80 for l in whole80 for x in range(0, 512, 3))
    assert abs(len(gpu80) / len(EXPERTS) - 0.8) < 0.05
    sides80 = mp.count_layers({"gpu": gpu80, "cpu": EXPERTS - gpu80})
    sides20 = mp.count_layers({"gpu": gpu20, "cpu": EXPERTS - gpu20})
    assert sides80["layers_all_gpu"] > 0 and sides80["layers_all_cpu"] == 0
    assert sides20["layers_all_cpu"] == sides80["layers_all_gpu"] and sides20["layers_all_gpu"] == 0


def test_choice_depends_on_the_seed_and_not_on_the_other_experts():
    def gpu(experts, share, seed):
        return mp.choose_gpu_experts(experts, share, seed)[0]
    assert gpu(EXPERTS, 0.8, seed=1) != gpu(EXPERTS, 0.8, seed=2)
    fewer = {k for k in EXPERTS if k[0] < 24}
    assert gpu(fewer, 0.8, seed=1) == gpu(EXPERTS, 0.8, seed=1) & fewer
    assert gpu(EXPERTS, 1.0, seed=1) == EXPERTS
    assert gpu(EXPERTS, 0.0, seed=1) == set()


def test_lp_lines_and_comparisons():
    row = mp.parse_lp("-0.50 5:-0.40 6:-1.20 7:-3.00 h=00ff".split())
    assert row == [-0.5, "00ff", [5, 6, 7], [-0.4, -1.2, -3.0]]
    same = mp.compare_rows([row, row], [row, row])
    assert same == {"top1": 1.0, "kl_mean": 0.0, "kl_max": 0.0, "identical": True}
    moved = mp.parse_lp("-0.50 6:-0.40 5:-1.20 7:-3.00 h=0100".split())
    m = mp.compare_rows([row, row], [row, moved])
    assert m["top1"] == 0.5 and not m["identical"] and 0 < m["kl_mean"] < m["kl_max"]
    assert abs(m["kl_max"] - mp.kl_divergence(row, moved)) < 1e-12
    # a token Q does not list counts at Q's least listed log probability
    missing = mp.parse_lp("-0.50 5:-0.40 6:-1.20 8:-4.00 h=0".split())
    assert mp.kl_divergence(row, missing) > 0


def test_incomplete_rows_and_missing_hashes_are_not_identical():
    row = mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=00ff".split())
    assert not mp.compare_rows([], [])["identical"]
    assert not mp.compare_rows([row], [row, row])["identical"]
    without_hash = [row[0], "", row[2], row[3]]
    assert not mp.compare_rows([without_hash], [without_hash])["identical"]
    for line in ("nan", "nan 5:-0.4 h=00ff", "-0.5 5:nan h=00ff", "-0.5 5:-0.4"):
        with pytest.raises(ValueError):
            mp.parse_lp(line.split())


def test_report_rejects_incomplete_or_incompatible_runs_and_accepts_prefix():
    row = mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=00ff".split())
    setup = {"rows": [row, row], "tok_s": 1, "reached": mp.count_layers({"gpu": {(0, 1)}, "cpu": set()})}
    old = {"forced": [5, 5], "prompt": {"ids": [1]}, "meta": {"pack": "test", "commit": "abc", "seed": 1},
           "setups": {name: copy.deepcopy(setup) for name in ("gpu", "cpu")}}
    new = copy.deepcopy(old)
    assert mp.report(new, old, exact=True)
    new["forced"] = [5]
    for item in new["setups"].values():
        item["rows"] = item["rows"][:1]
    assert mp.report(new, old, exact=True)
    new["setups"]["cpu"]["rows"] = []
    assert not mp.report(new, old, exact=True)
    new = copy.deepcopy(old)
    new["prompt"]["ids"] = [2]
    assert not mp.report(new, old)
    new = copy.deepcopy(old)
    new["setups"]["gpu"]["reached"]["cpu"] = 1
    assert not mp.report(new, old)


@pytest.mark.parametrize("name", ["gpu", "noise", "pair", "noise_env"])
def test_report_distinguishes_capacity_from_unplaced_experts(name, capsys):
    row = mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=00ff".split())
    setup = {"rows": [row], "tok_s": 1, "reached": mp.count_layers({"gpu": {(0, 1)}, "cpu": set()})}
    result = {"forced": [5], "meta": {"pack": "test", "commit": "abc", "seed": 1},
              "setups": {"gpu": copy.deepcopy(setup), name: copy.deepcopy(setup)}}
    target = result["setups"][name]
    target["reached"]["cpu"] = 1
    target["placed"] = {"gpu": 1, "listed": 2}
    assert mp.report(result, None)
    assert f"note: the GPUs hold too few experts, so the `{name}` setup used CPU experts" in capsys.readouterr().out
    target["placed"]["gpu"] = 2
    assert not mp.report(result, None)
    assert f"FAIL: the `{name}` setup used CPU experts" in capsys.readouterr().out


@pytest.mark.parametrize("limited_run", ["new", "old"])
def test_report_skips_capacity_limited_placements_but_checks_cpu(limited_run, capsys):
    """Checks that either run can exceed capacity without hiding changes in the CPU setup."""
    row = mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=00ff".split())
    setup = {"rows": [row], "tok_s": 1, "placed": {"gpu": 1, "listed": 1},
             "reached": mp.count_layers({"gpu": {(0, 1)}, "cpu": set()})}
    old = {"forced": [5], "prompt": {"ids": [1]}, "meta": {"pack": "test", "commit": "abc", "seed": 1},
           "setups": {name: copy.deepcopy(setup) for name in ("gpu", "mix80", "cpu")}}
    old["setups"]["cpu"]["placed"] = {"gpu": 0, "listed": 0}
    new = copy.deepcopy(old)
    limited = new if limited_run == "new" else old
    for name in ("gpu", "mix80"):
        limited["setups"][name]["placed"]["gpu"] = 0
        limited["setups"][name]["reached"]["cpu"] = 1
        limited["setups"][name]["rows"][0][1] = "different"
    assert mp.report(new, old, exact=True)
    assert capsys.readouterr().out.count("not comparable") == 2
    new["setups"]["cpu"]["rows"][0][1] = "changed_cpu"
    assert not mp.report(new, old, exact=True)


def test_report_allows_missing_optional_noise_but_rejects_missing_placements(capsys):
    """Keeps the optional second engine start separate from the required placement checks."""
    row = mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=00ff".split())
    setup = {"rows": [row], "tok_s": 1, "reached": mp.count_layers({"gpu": {(0, 1)}, "cpu": set()})}
    old = {"forced": [5], "prompt": {"ids": [1]}, "meta": {"pack": "test", "commit": "abc", "seed": 1},
           "setups": {name: copy.deepcopy(setup) for name in ("gpu", "cpu", "noise_env")}}
    new = copy.deepcopy(old)
    del new["setups"]["noise_env"]
    assert mp.report(new, old, exact=True)
    assert "note: noise_env not run (--noise-env)" in capsys.readouterr().out
    del new["setups"]["cpu"]
    assert not mp.report(new, old, exact=True)
    assert "FAIL: setups missing from result:" in capsys.readouterr().out


@pytest.mark.parametrize("capacity, expected_runs", [(False, 3), (True, 1)])
def test_gpu_retries_include_new_experts_and_preserve_request_shape(monkeypatch, capacity, expected_runs):
    calls, switched = [], []

    def run_placed(e, ids, forced, experts, **how):
        calls.append((set(experts), how))
        reached = {"gpu": set(experts), "cpu": {(0, len(calls))} if len(calls) < 3 else set()}
        return {"placed": {"gpu": len(experts) - int(capacity), "listed": len(experts)}}, reached

    monkeypatch.setattr(mp, "run_placed", run_placed)
    monkeypatch.setattr(mp, "switch_routing_off", switched.append)
    engine = object()
    mp.run_on_gpus(engine, [1], [5], {(0, 0)}, routing_off=True, rows=4, conversations=2)
    assert switched == [engine] and len(calls) == expected_runs
    for index, (experts, how) in enumerate(calls):
        assert experts == {(0, x) for x in range(index + 1)}
        assert how == {"rows": 4, "conversations": 2}


def test_pair_setup_uses_last_copy_even_when_it_finishes_first(monkeypatch):
    responses = iter(["RECORDING", "RECORDED gpu=0:1 cpu="])
    monkeypatch.setattr(mp, "ask_line", lambda *args: next(responses))
    lines = iter(["R p1 LP -0.5 5:-0.4 h=second", "R p1 DONE 1 0 0 20",
                  "R p0 LP -0.6 5:-0.3 h=first", "R p0 DONE 1 0 0 10"])
    commands = []
    engine = SimpleNamespace(ids=iter(range(2)), send=commands.append, until=lambda *args: next(lines))
    setup, reached = mp.run_setup(engine, [1], [5], conversations=2)
    assert len(commands) == 2 and setup["rows"][0][1] == "second" and setup["tok_s"] == 50
    assert reached == {"gpu": {(0, 1)}, "cpu": set()}


def test_gpu_stream_compares_with_the_snapshots_gpu_and_needs_no_cpu_expert(capsys):
    """Checks that a small machine's gpu_stream is held to a big machine's `gpu`, but only when the GPU computed all."""
    row = mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=00ff".split())
    setup = {"rows": [row], "tok_s": 1, "reached": mp.count_layers({"gpu": {(0, 1)}, "cpu": set()})}
    old = {"forced": [5], "prompt": {"ids": [1]}, "meta": {"pack": "test", "commit": "abc", "seed": 1},
           "setups": {name: copy.deepcopy(setup) for name in ("gpu", "cpu")}}
    new = copy.deepcopy(old)
    stream = new["setups"]["gpu_stream"] = copy.deepcopy(setup)
    stream.update(placed={"ram": 2, "listed": 2}, cpu_computed=0)
    stream["reached"] = mp.count_layers({"gpu": set(), "cpu": {(0, 1)}})   # (not in VRAM: read from the RAM)
    assert mp.report(new, old, exact=True)
    assert "identical (its gpu)" in capsys.readouterr().out
    stream["rows"] = [mp.parse_lp("-0.5 5:-0.4 6:-1.2 h=0100".split())]
    assert not mp.report(new, old, exact=True)
    capsys.readouterr()
    stream["cpu_computed"] = 3
    assert not mp.report(new, old, exact=True)
    assert "FAIL: the `gpu_stream` setup used CPU experts" in capsys.readouterr().out
    stream["placed"]["ram"] = 1
    assert mp.report(new, old, exact=True)
    out = capsys.readouterr().out
    assert "note: the RAM's pool holds too few experts" in out and "not comparable: the CPU computed 3" in out
    del new["setups"]["gpu_stream"]
    old["setups"]["gpu_stream"] = stream
    assert mp.report(new, old, exact=True)
    assert "note: gpu_stream not run (--gpu-stream)" in capsys.readouterr().out


@pytest.mark.parametrize("ram_full, expected_runs", [(False, 2), (True, 1)])
def test_gpu_stream_retries_with_the_experts_it_reached(monkeypatch, ram_full, expected_runs):
    placed, switched = [], []

    def ask_line(e, command, reply):
        listed = command.split("ram=", 1)[1].split(",")
        placed.append(set(listed))
        return f"PLACED 0 0 {len(listed) - int(ram_full)} {len(listed)}"

    def run_setup(e, ids, forced, placed):
        first = len(calls) == 0
        calls.append(placed)
        return {"cpu_computed": 4 if first else 0}, {"gpu": {(0, 0)}, "cpu": {(1, 2)} if first else set()}

    calls = []
    monkeypatch.setattr(mp, "ask_line", ask_line)
    monkeypatch.setattr(mp, "run_setup", run_setup)
    monkeypatch.setattr(mp, "switch_routing_off", switched.append)
    setup = mp.run_streamed("engine", [1], [5], {(0, 0)})
    assert switched == ["engine"] and len(calls) == expected_runs
    assert placed[-1] == ({"0:0"} if ram_full else {"0:0", "1:2"})
    assert setup["cpu_computed"] == (4 if ram_full else 0)
