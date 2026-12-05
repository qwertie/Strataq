"""tools/model_parity.py - whole-model answers by where the experts run, for the paged engines (strata-q38,
strata-ds41): do the CPU's experts give essentially the GPU's answers, and did a change move the answers?
(tests/model_parity/README.md)

    python tools/model_parity.py run --config strata-iq3_s.json --out results/parity/q38 [--save] -- --gpu-mib 55800
    python tools/model_parity.py compare NEW.json.gz [--snapshot OLD.json.gz] [--exact]

`run` starts the engine once.  Every setup is fed the same tokens: a short prompt and a fixed answer (teacher forcing,
the request key force=), one token a step, and at each position the engine reports the 20 most likely next tokens,
the forced token's log probability and a hash of the logits.  First a probe at the engine's own placement records
the experts the answer reaches (EXPERT_RECORD); then the setups place them (EXPERT_PLACE) and run:

  gpu     every expert the answer reaches on the GPU, and no other (the probe's, plus any the run reaches that the
          probe did not, until none is left out)
  noise   the same, the forced tokens read up to 4 a step: only the order of the sums can change
  pair    the same, two conversations forced alike in each step (the second one's rows; needs --concurrent 2)
  mix80   80% of them on the GPU, 20% on the CPU, chosen at random (--seed), with some layers wholly on the GPU
          (all their experts, also those the probe did not reach)
  mix20   the other 20% on the GPU and 80% on the CPU: some layers have no GPU expert
  cpu     none on the GPU

Where an engine gives `noise` and `pair` bitwise the same logits as `gpu` (strata-ds41's GPU path does not depend on
how rows are grouped), `--noise-env NAME=VALUE` starts the engine a second time with a setting of its own that
changes only the order of the sums (strata-ds41: STRATA_DS4_ATTN_SPLIT=1) and runs `gpu` there as `noise_env`.

`--gpu-stream` starts the engine once more with --gpu-experts-only and runs `gpu_stream`: the experts stay where the
engine puts them (the adaptive tier still moves them), the RAM's pool holds every expert the answer reaches
(EXPERT_PLACE ram=), and the GPU computes those its pool lacks from there.  It needs no GPU that holds them all, so a
small machine compares its GPU's answers with a big machine's `gpu` snapshot.

Each setup is compared with `gpu` of the same run and, with a snapshot (--snapshot, or the newest of the pack in
tests/model_parity/), with the same setup there: top-1 agreement, the KL divergence of the next-token distribution
(mean and max over positions; from the top 20, the rest as one bucket) and whether the logits are bitwise the same.
A snapshot also gives the prompt and the answer, so that the runs compare the same tokens.  `--save` keeps the result
as the pack's newest snapshot.  `compare` prints the same summary for two saved results and exits 1 on a FAIL.

Route prior and expert skips are set to 0 during the run (they make routing depend on placement) and put back after.
`run` starts strata-q38 with --pcie-frac 0, so that its GPU computes no expert a setup places on the CPU.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_rows  # noqa: E402
import strata_tokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from strata_common.expert_fill import wait_for_experts  # noqa: E402

SNAPSHOTS = os.path.join(os.path.dirname(ROOT), "tests", "model_parity")
FORMAT = "strata-model-parity"
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."
# Each family's chat template with thinking off, keyed by a part of the engine's file name.
TEMPLATES = {"q38": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
             "ds41": "<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜></think>"}
TOP = 20                # the most likely tokens each LP line lists
NOISE_ROWS = 4          # the forced tokens a step of the `noise` setup reads
PURE_LAYERS = 0.1       # the chance that a mixed setup puts a layer wholly on the side it favours
GPU_SHARE = {"mix80": 0.8, "mix20": 0.2, "cpu": 0.0}
# How far a setup may move from its snapshot and still pass: this many times the snapshot's own cpu-vs-gpu KL.
TOLERANCE = 2.0
OPTIONAL = {"noise_env", "gpu_stream"}   # the setups of a start of their own, which a run may leave out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="start the engine and run every setup")
    r.add_argument("--config", required=True, help="the run config (strata-<model>.json)")
    r.add_argument("--exe", help="the engine (default: the run config's)")
    r.add_argument("--out", required=True,
                   help="the result's path without .json.gz; the engine's output goes beside it")
    r.add_argument("--tokens", type=int, help="the forced answer's tokens: a new answer's (default 128), or the first "
                                              "of the snapshot's (a short test, compared with its first positions)")
    r.add_argument("--seed", type=int, default=1, help="chooses the mixed setups' experts")
    r.add_argument("--snapshot", help="compare with this result (default: the pack's newest in tests/model_parity)")
    r.add_argument("--no-snapshot", action="store_true", help="compare with no snapshot; generate a new answer")
    r.add_argument("--save", action="store_true", help="keep the result as the pack's newest snapshot")
    r.add_argument("--exact", action="store_true", help="pass only when every setup is bitwise the snapshot's")
    r.add_argument("--noise-env", metavar="NAME=VALUE", help="a second start with this setting runs `gpu` again")
    r.add_argument("--gpu-stream", action="store_true",
                   help="a start with --gpu-experts-only runs `gpu_stream`: the GPU computes every expert")
    r.add_argument("engine_args", nargs=argparse.REMAINDER, help="-- then engine arguments that go last")
    c = sub.add_parser("compare", help="compare two saved results")
    c.add_argument("result")
    c.add_argument("--snapshot", help="default: the pack's newest in tests/model_parity other than the result")
    c.add_argument("--exact", action="store_true")
    a = ap.parse_args()
    if a.command == "compare":
        new = load(a.result)
        old = load(a.snapshot) if a.snapshot else find_snapshot(new["meta"]["pack"], exclude=a.result)
        if old is None:
            ap.error("compare needs a snapshot")
        sys.exit(0 if report(new, old, a.exact) else 1)
    sys.exit(0 if run(a) else 1)


def run(a) -> bool:
    """Starts the engine of `a` (run's arguments), runs every setup, writes the result and prints the summary; gets
    whether it passed."""
    cfg = json.load(open(a.config, encoding="utf-8"))
    exe = a.exe or cfg["exe"]
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shown = [x for x in cfg["args"] if x != "--vision"] + ["--save-on-shutdown", "off"]
    if "q38" in os.path.basename(exe):
        shown += ["--pcie-frac", "0"]
    shown += [x for x in a.engine_args if x != "--"]
    pack = get_arg(shown, "--pack")
    private = copy_small_pack(os.path.join(cfg.get("cwd") or ".", pack) if pack else None, out + "-pack")
    # the run's own folders stay out of the result (`shown`), which a snapshot keeps in the repository
    args = [private if private and x == pack else x for x in shown] + ["--pause-dir", out + "-pause"]
    pack_key = get_pack_key(exe, pack)
    snapshot = None if a.no_snapshot else load(a.snapshot) if a.snapshot else find_snapshot(pack_key)
    env = dict(os.environ, **cfg.get("env", {}))
    env["PATH"] = os.pathsep.join(cfg.get("lib_dirs", [])) + os.pathsep + env["PATH"]
    try:
        result, experts = with_engine([exe, "--serve", *args], cfg.get("cwd"), env, out,
                                      lambda e: check(e, exe, cfg["tokenizer"], snapshot, a.tokens, a.seed))
        if a.noise_env:
            name, value = a.noise_env.split("=", 1)
            result["meta"]["noise_env"] = a.noise_env
            result["setups"]["noise_env"] = with_engine(
                [exe, "--serve", *args], cfg.get("cwd"), dict(env, **{name: value}), out + "-noise",
                lambda e: run_on_gpus(e, result["prompt"]["ids"], result["forced"], experts, routing_off=True)[0])
        if a.gpu_stream:
            result["setups"]["gpu_stream"] = with_engine(
                [exe, "--serve", *args, "--gpu-experts-only"], cfg.get("cwd"), env, out + "-stream",
                lambda e: run_streamed(e, result["prompt"]["ids"], result["forced"], experts))
    finally:
        shutil.rmtree(out + "-pause", ignore_errors=True)
        if private:
            shutil.rmtree(private, ignore_errors=True)
    add_meta(result, pack_key, exe, shown, cfg)
    save(result, out + ".json.gz")
    if a.save:
        name = f"{result['meta']['date'][:10]}-{result['meta']['commit'][:9]}.json.gz"
        path = os.path.join(SNAPSHOTS, pack_key, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save(result, path)
        print(f"snapshot saved: {os.path.relpath(path, ROOT)}")
    return report(result, snapshot, a.exact)


def check_warm_engine(e: measure_rows.Engine, exe: str, args: list[str], cfg: dict, out: str) -> bool:
    """Runs `check` on the engine `e` that measure_rows.py started with `args` and run config `cfg` (its --parity,
    during its warm-up), against the pack's newest snapshot; writes the result to `out`.json.gz and prints the
    summary; gets whether it passed."""
    pack_key = get_pack_key(exe, get_arg(args, "--pack"))
    snapshot = find_snapshot(pack_key)
    result, _ = check(e, exe, cfg["tokenizer"], snapshot)
    add_meta(result, pack_key, exe, args, cfg)
    save(result, out + ".json.gz")
    return report(result, snapshot)


def with_engine(cmd: list[str], cwd: str | None, env: dict, out: str, use):
    """Starts the engine `cmd`, waits until its experts are loaded, gets use(engine) and ends the engine."""
    e = measure_rows.Engine(cmd, cwd, env, out, [])
    try:
        e.until("READY")
        wait_for_experts(e.ask_memory)
        got = use(e)
        e.quit()
        return got
    finally:
        if e.p.poll() is None:
            e.p.kill()


def check(e: measure_rows.Engine, exe: str, tokenizer: str, snapshot: dict | None, tokens: int | None = None,
          seed: int = 1) -> tuple[dict, set]:
    """Runs the probe and every setup on engine `e` (started, its experts loaded, idle) and puts its placement and
    settings back after; gets the result without the pack, the engine's path and its arguments (run adds them), and
    the experts the `gpu` setup reached.  `snapshot` gives the prompt and the answer (its first `tokens` tokens);
    without one the answer is the engine's own greedy answer of `tokens` (default 128) tokens.  Teacher forcing makes a
    position's logits depend only on the tokens up to it, so a short run compares with the snapshot's first positions.
    measure_rows.py calls it during its warm-up."""
    routing = switch_routing_off(e)
    try:
        if snapshot:
            prompt, ids, forced = snapshot["prompt"]["text"], snapshot["prompt"]["ids"], snapshot["forced"][:tokens]
        else:
            template = next(t for k, t in TEMPLATES.items() if k in os.path.basename(exe))
            prompt = PROMPT
            ids = strata_tokenizer.load_folder(tokenizer).encode(template.format(prompt), parse_special=True)
            forced = generate(e, ids, tokens or 128)
        result = {"format": FORMAT, "version": 1, "prompt": {"text": prompt, "ids": ids}, "forced": forced,
                  "meta": {"commit": get_commit(), "date": datetime.datetime.now().isoformat(timespec="seconds"),
                           "seed": seed, "pure_layers": PURE_LAYERS, "noise_rows": NOISE_ROWS}, "setups": {}}
        setups = result["setups"]
        print("probe: the engine's own placement", flush=True)
        setups["probe"], reached = run_setup(e, ids, forced)
        setups["gpu"], reached = run_on_gpus(e, ids, forced, reached["gpu"] | reached["cpu"])
        experts = reached["gpu"] | reached["cpu"]   # the mixed setups' choice, whatever the noise runs reach
        result["meta"]["experts"] = len(experts)
        setups["noise"], _ = run_on_gpus(e, ids, forced, experts, rows=NOISE_ROWS)
        setups["pair"], _ = run_on_gpus(e, ids, forced, experts, conversations=2)
        for name, share in GPU_SHARE.items():
            setups[name], _ = run_placed(e, ids, forced, *choose_gpu_experts(experts, share, seed))
    finally:
        ask_line(e, "EXPERT_PLACE default", "PLACED")
        if routing:
            e.ask("CHANGE_SETTINGS " + " ".join(f"{k}={v}" for k, v in routing.items()), "END_MEMORY")
    return result, experts


def switch_routing_off(e: measure_rows.Engine) -> dict:
    """Sets the route prior and the expert skips to 0 where the engine has them and they are not; gets their old values,
    for a CHANGE_SETTINGS that puts them back."""
    settings = read_settings(e.ask_memory())
    routing = {k: settings[k] for k in ("route_prior_pct", "expert_skip_hack", "expert_drop_pct_hack", "disk_skip_hack")
               if settings.get(k, "0") != "0"}
    if routing:
        e.ask("CHANGE_SETTINGS " + " ".join(f"{k}=0" for k in routing), "END_MEMORY")
    return routing


def run_on_gpus(e: measure_rows.Engine, ids: list[int], forced: list[int], experts: set, routing_off: bool = False,
                **how) -> tuple[dict, dict]:
    """Runs the forced request with `experts` on the GPUs and no others (run_placed, which takes `how`), then again
    with the experts it reached outside them added, until it reaches none (at most 8 runs) or the GPUs hold no more;
    gets the last run's setup and reached experts.  `routing_off` first switches routing that depends on placement off
    (a start of its own, which puts nothing back)."""
    if routing_off:
        switch_routing_off(e)
    for _ in range(8):
        setup, reached = run_placed(e, ids, forced, experts, **how)
        if not reached["cpu"] or setup["placed"]["gpu"] < setup["placed"]["listed"]:
            break
        experts = experts | reached["cpu"]
    return setup, reached


def run_streamed(e: measure_rows.Engine, ids: list[int], forced: list[int], experts: set) -> dict:
    """Runs the forced request on an engine started with --gpu-experts-only, `experts` in the RAM's pool and the GPUs'
    pools as the engine fills them, then again with the experts it reached outside `experts` added, until the CPU
    computed none (at most 8 runs) or the RAM's pool holds no more; gets the last run's setup."""
    switch_routing_off(e)
    for _ in range(8):
        listed = ",".join(f"{l}:{x}" for l, x in sorted(experts))
        held, total = map(int, ask_line(e, "EXPERT_PLACE ram=" + listed, "PLACED").split()[3:5])
        if held < total:
            print(f"  the RAM's pool holds {held} of the {total} experts placed in it", flush=True)
        setup, reached = run_setup(e, ids, forced, placed={"ram": held, "listed": total})
        if not setup["cpu_computed"] or held < total or reached["gpu"] | reached["cpu"] <= experts:
            return setup
        experts = experts | reached["gpu"] | reached["cpu"]
    return setup


def run_placed(e: measure_rows.Engine, ids: list[int], forced: list[int], experts: set, layers: set = frozenset(),
               **how) -> tuple[dict, dict]:
    """Puts `experts` and every expert of `layers` on the GPUs and no others (EXPERT_PLACE) and runs the forced request
    there (run_setup, which takes `how`)."""
    listed = [f"{l}:*" for l in sorted(layers)] + [f"{l}:{x}" for l, x in sorted(experts) if l not in layers]
    on, total = map(int, ask_line(e, "EXPERT_PLACE gpu=" + ",".join(listed), "PLACED").split()[1:3])
    if on < total:
        print(f"  the GPUs hold {on} of the {total} experts placed on them", flush=True)
    return run_setup(e, ids, forced, placed={"gpu": on, "listed": total}, **how)


def run_setup(e: measure_rows.Engine, ids: list[int], forced: list[int], rows: int = 1, conversations: int = 1,
              placed: dict | None = None) -> tuple[dict, dict]:
    """Runs the forced request (`conversations` copies at once, `rows` forced tokens a step) with the experts as they
    are placed now, recording the experts it reaches; gets the setup's part of the result, with the last copy's rows
    and decode speed, and the reached experts ({"gpu": set, "cpu": set} of (layer, expert), by whether a GPU's pool
    holds them).  Its cpu_computed is how many experts the CPU computed (each once a step; -1: an engine that does not
    say)."""
    ask_line(e, "EXPERT_RECORD start", "RECORDING")
    rids = [f"p{next(e.ids)}" for _ in range(conversations)]
    for rid in rids:
        e.send(f"RUN {rid} {len(forced)} logprobs={TOP} force={join(forced)} force_rows={rows} {join(ids)}")
    out, done = {rid: [] for rid in rids}, {}
    while len(done) < len(rids):
        _, rid, kind, *rest = e.until(*(f"R {rid} " for rid in rids)).split()
        if kind == "LP":
            out[rid].append(parse_lp(rest))
        elif kind == "DONE":
            done[rid] = rest
    fields = dict(f.split("=", 1) for f in ask_line(e, "EXPERT_RECORD stop", "RECORDED").split()[1:])
    reached = {side: parse_experts(fields[side]) for side in ("gpu", "cpu")}
    last = done[rids[-1]]
    setup = {"rows": out[rids[-1]], "tok_s": round(int(last[0]) * 1000 / max(float(last[3]), 1e-9), 2),
             "reached": count_layers(reached), "cpu_computed": int(fields.get("cpu_computed", -1))}
    if placed:
        setup["placed"] = placed
    print(f"  {len(setup['rows'])} positions, {setup['tok_s']} tok/s, reached {setup['reached']}", flush=True)
    return setup, reached


def choose_gpu_experts(experts: set, share: float, seed: int) -> tuple[set, set]:
    """Gets the experts of `experts` that a mixed setup with `share` of them on the GPU puts there, and the layers
    whose every expert it puts there.  With chance PURE_LAYERS a layer goes wholly to the side `share` favours (on the
    GPU, also its experts that `experts` lacks, so that one reached only in this setup does not break it); each other
    expert goes there with the chance that makes `share` the expected share.  The draws hash the seed and the expert,
    so that they do not depend on the other experts, and `share` and 1 - share choose complementary halves."""
    favoured = max(share, 1 - share)
    p = max(favoured - PURE_LAYERS, 0) / (1 - PURE_LAYERS)
    pure = {l for l, _ in experts if draw(seed, l) < PURE_LAYERS}
    major = {(l, x) for l, x in experts if l in pure or draw(seed, l, x) < p}
    return (major, pure) if share >= 0.5 else (experts - major, set())


def report(new: dict, old: dict | None, exact: bool = False) -> bool:
    """Prints each setup's agreement with `gpu` of `new` and with the same setup of the snapshot `old`, and a PASS or
    FAIL line; gets whether it passed.  Without `exact`, a setup passes when its mean KL from the snapshot is at most
    TOLERANCE times the snapshot's cpu-vs-gpu mean KL; with it, only when its logits are bitwise the snapshot's.  A
    setup whose requested GPU placement did not fit in either run is not compared with the snapshot."""
    print(f"\n{new['meta']['pack']} at {new['meta']['commit'][:9]}: {len(new['forced'])} forced tokens, "
          f"{new['meta'].get('experts')} experts reached, seed {new['meta']['seed']}")
    print("| setup | tok/s | layers all GPU / all CPU | vs gpu: top-1, KL mean, KL max | vs snapshot |")
    print("|---|---:|---|---|---|")
    setups = new["setups"]
    ok, tolerance = True, None
    for name in ("gpu", "noise", "pair", "noise_env", "gpu_stream"):
        if name not in setups or not (setups[name]["cpu_computed"] if name == "gpu_stream" else
                                      setups[name]["reached"]["cpu"]):
            continue
        placed = setups[name].get("placed", {})
        pool = "RAM's pool holds" if name == "gpu_stream" else "GPUs hold"
        held = placed.get("ram", placed.get("gpu")) == placed.get("listed")
        print(("FAIL: " if held else f"note: the {pool} too few experts, so ") +
              f"the `{name}` setup used CPU experts")
        ok &= not held
    if old:
        missing = old["setups"].keys() - setups.keys() - {"probe"}
        if missing - OPTIONAL:
            print("FAIL: setups missing from result: " + ", ".join(sorted(missing)))
            ok = False
        for name in sorted(missing & OPTIONAL):
            print(f"note: {name} not run (--{name.replace('_', '-')})")
        tolerance = TOLERANCE * compare_rows(old["setups"]["cpu"]["rows"], old["setups"]["gpu"]["rows"])["kl_mean"]
        if (old["forced"][:len(new["forced"])] != new["forced"] or
                old["prompt"]["ids"] != new["prompt"]["ids"] or old["meta"]["pack"] != new["meta"]["pack"]):
            print("FAIL: incompatible snapshot pack or tokens")
            ok = False
            old = None
    for name, setup in setups.items():
        if len(setup["rows"]) != len(new["forced"]) or not setup["rows"]:
            print(f"FAIL: {name} did not report every forced position")
            ok = False
        vs_gpu = describe(compare_rows(setup["rows"], setups["gpu"]["rows"])) if name != "gpu" else "-"
        vs_old = "-"
        # a snapshot without gpu_stream has its `gpu`, which should give the same numbers
        old_name = name if not old or name in old["setups"] or name != "gpu_stream" else "gpu"
        if old and (why := get_incomparability(setup)):
            vs_old = f"not comparable: {why}"
        elif old and (why := get_incomparability(old["setups"].get(old_name, {}))):
            vs_old = f"not comparable: the snapshot's {why}"
        elif old and old_name in old["setups"] and name != "probe":
            m = compare_rows(setup["rows"], old["setups"][old_name]["rows"][:len(new["forced"])])
            passed = m["identical"] if exact else m["identical"] or m["kl_mean"] <= tolerance
            passed &= len(setup["rows"]) == len(old["setups"][old_name]["rows"][:len(new["forced"])])
            ok &= passed
            vs_old = ("identical" if m["identical"] else describe(m)) + ("" if passed else " FAIL")
            vs_old += f" (its {old_name})" if old_name != name else ""
        elif old and name != "probe":
            ok = False
            vs_old = "FAIL: setup missing from snapshot"
        layers = setup["reached"]
        print(f"| {name} | {setup['tok_s']} | {layers['layers_all_gpu']} / {layers['layers_all_cpu']} | {vs_gpu} | "
              f"{vs_old} |")
    if old:
        rule = ("bitwise identical" if exact else
                f"mean KL at most {tolerance:.2e}, {TOLERANCE}x the snapshot's cpu-vs-gpu")
        print(f"{'PASS' if ok else 'FAIL'} against {old['meta']['commit'][:9]} ({rule})")
    return ok


def get_incomparability(setup: dict) -> str | None:
    """Says why a setup did not run as it asked: its GPUs held too few of the experts placed on them, or (gpu_stream)
    the CPU computed experts; None when it did."""
    placed = setup.get("placed", {})
    if "gpu" in placed and placed["gpu"] != placed["listed"]:
        return f"the GPUs held {placed['gpu']} of {placed['listed']}"
    if "ram" in placed and setup.get("cpu_computed"):
        return f"the CPU computed {setup['cpu_computed']} experts (the RAM held {placed['ram']} of {placed['listed']})"
    return None


def compare_rows(a: list, b: list) -> dict:
    """Compares two setups' rows at the positions both have: the share where their most likely tokens agree,
    KL(a || b)'s mean and max, and whether every logits hash is the same."""
    kls = [kl_divergence(x, y) for x, y in zip(a, b)]
    return {"top1": sum(x[2][0] == y[2][0] for x, y in zip(a, b)) / max(len(kls), 1),
            "kl_mean": sum(kls) / max(len(kls), 1), "kl_max": max(kls, default=0.0),
            "identical": bool(a) and len(a) == len(b) and all(x[1] and x[1] == y[1] for x, y in zip(a, b))}


def kl_divergence(a: list, b: list) -> float:
    """Gets KL(P || Q) of two rows' next-token distributions from their top tokens: P's listed tokens, each with Q's
    log probability where Q lists it (else Q's least listed one, which Q's own is below), and the rest of each as one
    bucket.  An approximation: it never counts the tokens neither lists."""
    q_lp = dict(zip(b[2], b[3]))
    floor = min(b[3])
    kl, p_rest, q_rest = 0.0, 1.0, 1.0
    for token, lp in zip(a[2], a[3]):
        q = q_lp.get(token, floor)
        kl += math.exp(lp) * (lp - q)
        p_rest -= math.exp(lp)
        q_rest -= math.exp(q)
    p_rest, q_rest = max(p_rest, 1e-12), max(q_rest, 1e-12)
    return max(kl + p_rest * math.log(p_rest / q_rest), 0.0)


def describe(m: dict) -> str:
    """Formats agreement, divergence and the logits-hash check for the printed table."""
    return f"{100 * m['top1']:.1f}%, {m['kl_mean']:.2e}, {m['kl_max']:.2e}" + (" (identical)" if m["identical"] else "")


def count_layers(reached: dict) -> dict:
    """Counts the reached experts on each side, and the layers whose reached experts are all on one side."""
    layers = {}
    for side in ("gpu", "cpu"):
        for l, _ in reached[side]:
            layers.setdefault(l, set()).add(side)
    return {"gpu": len(reached["gpu"]), "cpu": len(reached["cpu"]),
            "layers_all_gpu": sum(s == {"gpu"} for s in layers.values()),
            "layers_all_cpu": sum(s == {"cpu"} for s in layers.values())}


def generate(e: measure_rows.Engine, ids: list[int], tokens: int) -> list[int]:
    """Gets the engine's greedy answer of up to `tokens` tokens to the prompt `ids`."""
    rid = f"g{next(e.ids)}"
    e.send(f"RUN {rid} {tokens} {join(ids)}")
    answer, prefix = [], f"R {rid} "
    while not (line := e.until(prefix)[len(prefix):]).startswith("DONE"):
        if line.startswith("T "):
            answer.append(int(line.split()[1]))
    return answer


def parse_lp(fields: list[str]) -> list:
    """Reads an LP line's fields (after "LP") into a row: [forced token's log probability, logits hash, the listed
    token ids, their log probabilities]."""
    pairs = [f.split(":") for f in fields[1:] if not f.startswith("h=")]
    if not pairs or not all(math.isfinite(float(lp)) for _, lp in pairs) or not math.isfinite(float(fields[0])):
        raise ValueError("missing or nonfinite log probabilities")
    if not any(f.startswith("h=") and len(f) > 2 for f in fields):
        raise ValueError("missing logits hash")
    return [float(fields[0]), next((f[2:] for f in fields if f.startswith("h=")), ""),
            [int(t) for t, _ in pairs], [float(lp) for _, lp in pairs]]


def parse_experts(text: str) -> set:
    """Reads the protocol's comma-separated layer:expert pairs."""
    return {tuple(map(int, item.split(":"))) for item in text.split(",") if item}


def read_settings(memory: list[str]) -> dict:
    """Gets the SETTINGS line of a GET_MEMORY_USE answer as a dict of strings."""
    line = next((x for x in memory if x.startswith("SETTINGS")), "SETTINGS")
    return dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)


def ask_line(e: measure_rows.Engine, command: str, reply: str) -> str:
    """Sends `command` as an ASK and gets its one-line answer, which must start with `reply`."""
    cid = f"c{next(e.ids)}"
    e.send(f"ASK {cid} {command}")
    line = e.until(f"C {cid} ")[len(f"C {cid} "):].strip()
    if not line.startswith(reply):
        raise SystemExit(f"{command.split()[0]}: {line}")
    return line


def draw(*key) -> float:
    """Gets a number in [0, 1) that depends only on `key`."""
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big") / 2 ** 64


def add_meta(result: dict, pack_key: str, exe: str, args: list[str], cfg: dict) -> None:
    """Adds what ran to `result`: the pack, the engine and its hash, its arguments and the run config's environment."""
    result["meta"].update(pack=pack_key, exe=exe, exe_sha256=hash_file(exe), args=args, env=cfg.get("env", {}))


def find_snapshot(pack_key: str, exclude: str | None = None) -> dict | None:
    """Gets the newest snapshot of `pack_key` in tests/model_parity (by its date), or None."""
    folder = os.path.join(SNAPSHOTS, pack_key)
    paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".json.gz")] \
        if os.path.isdir(folder) else []
    paths = [p for p in paths if not (exclude and os.path.samefile(p, exclude))]
    return max((load(p) for p in paths), key=lambda r: r["meta"]["date"], default=None)


def get_pack_key(exe: str, pack: str | None) -> str:
    """Names the model pack of a run: the engine family and the pack folder's name (q38-iq3_s)."""
    family = next((k for k in TEMPLATES if k in os.path.basename(exe)), "engine")
    return f"{family}-{os.path.basename(os.path.normpath(pack or 'nopack'))}"


def copy_small_pack(pack: str | None, to: str) -> str | None:
    """Copies the pack folder to `to` when it is under 256 MB (DeepSeek's engine rewrites the pack's expert profile
    after each request, which the run must not leave behind); gets the copy's path, or None."""
    if not pack or not os.path.isdir(pack):
        return None
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(pack) for f in fs)
    if size >= 256 << 20:
        return None
    shutil.rmtree(to, ignore_errors=True)
    shutil.copytree(pack, to, ignore=shutil.ignore_patterns("*.tmp"))
    return to


def get_arg(args: list[str], name: str) -> str | None:
    """Gets the last value of a separate-word engine option."""
    return args[len(args) - 1 - args[::-1].index(name) + 1] if name in args else None


def get_commit() -> str:
    """Gets the checkout's commit, with "-dirty" when C++ sources differ from it."""
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", "src", "include") else "")


def hash_file(path: str) -> str:
    """Identifies the executable used to produce a snapshot."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def join(ids: list[int]) -> str:
    """Formats token ids for the engine's line protocol."""
    return ",".join(map(str, ids))


def load(path: str) -> dict:
    """Reads a compressed parity result."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save(result: dict, path: str) -> None:
    """Writes `result` as compact, gzipped JSON."""
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(result, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
