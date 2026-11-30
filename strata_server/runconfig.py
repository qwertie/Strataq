"""strata_server/runconfig.py - #564: the web page's Settings view of the run config (strata-<model>.json).

A short list of documented keys can be read and changed from Strata's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as strata-<model>.json.bak.  The server reads the config when it starts, so a change is
used from the next start on.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from strata_common import user_args
from strata_base import atomic as _atomic_mod

# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block.
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("mtp", "bool", "Draft layer (MTP): off starts the engine without it (about 1 GB less graphics memory, slower words per second); "
                    "empty or on: as installed"),
    ("lazy_load", "bool", "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("open_browser", "bool", "Open the chat page in the browser when the model is ready"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}

# The settings the Memory panel changes live (POST /v1/memory sends them to the engine as CHANGE_SETTINGS). Each is the
# engine setting of its name with "-" for "_" (src/common/settings_list.cpp, live entries), and its default is that
# setting's own option in "args" (get_live_flag). Not in EDITABLE: the memory endpoint is their one writer. A GPU other
# than the first (memory_mib.gpu<N>) can be changed live, but has no flag to save it to.
LIVE_SETTINGS = ("memory_mib.gpu0", "memory_mib.ram", "tokens_min", "context", "vram_conversations",
                 "conversation_idle_seconds", "decode_share_percent", "prompt_turn_ms", "prefill_chunk", "tokens_max",
                 "ssd_pause_mib", "rows", "suffix_draft", "lookup_chain", "lookahead", "concurrent", "drafter",
                 "save_on_shutdown", "vram_reserve_mib", "batch_groups", "expert_skip_hack", "expert_drop_pct_hack",
                 "disk_skip_hack", "route_prior_pct", "draft_confidence_pct", "draft_cumulative_pct",
                 "expert_half_life", "copy_back", "adapt_overlap", "step_profile", "draft_rule")
# The live settings whose engine setting has another name: the pools' sizes and the panel's per-conversation limit.
_FIELD_SETTINGS = {"memory_mib.gpu0": "gpu-mib", "memory_mib.ram": "ram-mib", "context": "conversation-tokens"}


def get_live_flag(key: str) -> str:
    """Gets the engine option that holds live setting `key`'s default in "args": --<its engine setting>."""
    return "--" + _FIELD_SETTINGS.get(key, key.replace("_", "-"))


LIVE_FLAGS = {key: get_live_flag(key) for key in LIVE_SETTINGS}
# The live settings that are switches: CHANGE_SETTINGS and the run config spell them "on" or "off".
_LIVE_SWITCHES = ("drafter", "save_on_shutdown", "shared_memory", "step_profile", "adapt_overlap")
# The live settings that take one of a few words, with those words.
_LIVE_WORDS = {"copy_back": ("auto", "on", "off")}
# The texts the live draft_rule setting takes (include/strata/common/kernels/draft_rule.hpp, parse_draft_rule).
_DRAFT_RULE = re.compile(r"exact|speculative|typical|lower-temperature|top-[1-9][0-9]?")
# The switches that hold for the one change they come with, so have no default: shared_memory=on lets that change's
# GPU pools grow past the dedicated memory into shared memory.
_ONE_CHANGE = ("shared_memory",)
# The numeric live settings whose range is not "at least 0": (least, most); the engine checks the rest (concurrent
# against its batch slots, lookahead against rows, rows against its verify windows: 8, or 16 in a wide build).
_LIVE_RANGE = {"rows": (1, 16), "concurrent": (1, None), "context": (1, None), "vram_conversations": (1, None),
               "expert_drop_pct_hack": (0, 100), "route_prior_pct": (0, 10000),
               "expert_skip_hack": (-2147483647, None),   # (-R: keep each token's top R)
               "draft_confidence_pct": (0, 100), "draft_cumulative_pct": (0, 100),
               "expert_half_life": (0, 2147483647)}
# Alternate spellings accepted by the page-pool engines, removed when their canonical flag is saved.
_LIVE_ALIASES = {"--vram-reserve-mib": ("--reserve-mib",), "--prefill-chunk": ("--chunk",),
                 "--expert-skip-hack": ("--route-tail-skip",)}
# The alternate spellings whose value counts other units, with the conversion to the canonical flag's (the engines'
# converting aliases): --route-tail-skip R keeps each token's top R, which --expert-skip-hack spells -R.
_ALIAS_VALUES = {"--route-tail-skip": lambda r: -r}
# Alternate spellings that a saved default writes over in place instead: setup and its tools find Qwen's prompt chunk
# by --prefill (setup_config.py, vram_fit.py, tune_knobs.py).
_KEPT_ALIASES = {"--prefill-chunk": ("--prefill",)}


def _arg(cfg: dict, flag: str):
    """Gets the last value of a live flag, including its alternate spellings, as the engine reads it."""
    flags = (flag, *_LIVE_ALIASES.get(flag, ()), *_KEPT_ALIASES.get(flag, ()))
    for group in reversed(user_args.groups(cfg.get("args"))):
        if group[0] in flags and len(group) > 1:
            v = int(group[1]) if re.fullmatch(r"-?[0-9]+", group[1]) else group[1]
            return _ALIAS_VALUES[group[0]](v) if group[0] in _ALIAS_VALUES and isinstance(v, int) else v
    return None


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = cfg.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    return cfg.get(key)


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, help_ in EDITABLE:
        k = kind[0] if isinstance(kind, tuple) else kind
        out.append({"key": key, "value": value_of(cfg, key), "help": help_,
                    "kind": "number" if k in ("sampling", "int>=0", "num>=0") else k,
                    **({"choices": kind[1]} if k == "enum" else {})})
    return {"file": Path(path).name, "keys": out,
            "note": "Saved to the run config; used from the next start of the model."}


def check_live(changes, to_default: bool, cards: list[str] | None = None) -> dict:
    """Checks POST /v1/memory's "set" ({setting: value}): gets the values as CHANGE_SETTINGS spells them (whole
    numbers; _LIVE_SWITCHES "on" or "off"; _LIVE_WORDS one of their words; draft_rule its text), or raises a
    ValueError naming the first bad setting or value.  `to_default`: the values are to be saved to the run config
    too, so only settings with a flag there are accepted; `cards`: the engine's GPU pool settings
    (get_card_settings), which --gpu-mib holds (one size per card: its pool and dense weights)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<setting>": <value>, ...}}')
    out = {}
    for key, v in changes.items():
        if key not in LIVE_FLAGS and key not in _ONE_CHANGE and not _is_card_setting(key):
            raise ValueError(f"{key!r} is not a memory setting (expected memory_mib.gpu<N>, "
                             f"memory_mib.gpu<N>.<card> or one of {', '.join((*LIVE_FLAGS, *_ONE_CHANGE))})")
        if to_default and key not in LIVE_FLAGS and key not in _ONE_CHANGE and key not in (cards or []):
            raise ValueError(f"{key} has no default in the run config; change it for this session only")
        if key in _LIVE_SWITCHES:
            if not isinstance(v, bool) and v not in ("on", "off"):
                raise ValueError(f'{key}: expected true, false, "on" or "off", not {v!r}')
            out[key] = "on" if v in (True, "on") else "off"
        elif key in _LIVE_WORDS:
            if v not in _LIVE_WORDS[key]:
                raise ValueError(f"{key}: expected one of {', '.join(_LIVE_WORDS[key])}, not {v!r}")
            out[key] = v
        elif key == "draft_rule":
            if not isinstance(v, str) or not _DRAFT_RULE.fullmatch(v):
                raise ValueError(f"draft_rule: expected exact, speculative, typical, lower-temperature or top-1 to "
                                 f"top-99, not {v!r}")
            out[key] = v
        else:
            out[key] = _number(key, v, True, *_LIVE_RANGE.get(key, (0, None)))
    return out


def read_live_defaults(path: str | Path | None) -> dict:
    """Gets the defaults the run config at `path` holds for LIVE_FLAGS' settings ({setting: value}; None: not set,
    or no readable run config).  For GET /v1/memory."""
    try:
        cfg = load(path) if path else {}
    except (OSError, ValueError):
        cfg = {}
    return {key: _arg(cfg, flag) for key, flag in LIVE_FLAGS.items()}


def apply_live(cfg: dict, values: dict, settings: dict | None = None) -> tuple[dict, list[str]]:
    """Gets the config with check_live's `values` written as their engine flags in "args" (as the person's, as
    apply does), and the settings whose default changed.  `settings`: the engine's settings after the change; a GPU
    card's memory (get_card_settings: its pool and dense weights) is saved as --gpu-mib's list of every card's, in
    the cards' order."""
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    cards = get_card_settings(settings or {})
    changed = []
    if any(key in cards for key in values):
        sizes = ",".join(str(values.get(k, settings[k])) for k in cards)
        if str(_arg(new, "--gpu-mib")) != sizes:
            _set_arg(new, "--gpu-mib", sizes)
            changed = list(cards)
    for key, v in values.items():
        if key in cards or key in _ONE_CHANGE:
            continue
        flag = LIVE_FLAGS[key]
        if _arg(new, flag) != v:
            _set_arg(new, flag, v)
            changed.append(key)
    return new, changed


def get_card_settings(settings: dict) -> list[str]:
    """Gets the engine's GPU pool settings (memory_mib.gpu<N>, memory_mib.gpu<N>.<card>) in its cards' order."""
    return [key for key in settings if _is_card_setting(key)]


def _is_card_setting(key: str) -> bool:
    return re.fullmatch(r"memory_mib\.gpu[0-9]+(\.[0-9]+)?", key) is not None


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if v is None:
        return None
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        if key == "lazy_load" and v and cfg.get("vision"):
            raise ValueError("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=1, hi=64)


def apply(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        if value_of(new, key) == v:
            continue
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] == "sampling":
            s = dict(new.get("sampling") or {}) if isinstance(new.get("sampling"), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                new["sampling"] = s
            else:
                new.pop("sampling", None)
        elif v is None:
            new.pop(key, None)
        else:
            new[key] = v
        changed.append(key)
    return new, changed


def _set_arg(cfg: dict, flag: str, v) -> None:
    """Sets engine option `flag` to `v` (None: removes it) in cfg's "args", in place, as the person's own (user_args),
    so that it survives setup and the app writing "args" again."""
    mine = user_args.capture(cfg)
    a = list(cfg.get("args") or [])
    kept = _KEPT_ALIASES.get(flag, ())
    flags = (flag, *_LIVE_ALIASES.get(flag, ()), *kept)
    target = next((name for name in kept if name in a), flag)
    positions = [i for i, token in enumerate(a) if token in flags]
    for i in reversed(positions):
        end = i + 2 if i + 1 < len(a) and not str(a[i + 1]).startswith("--") else i + 1
        del a[i:end]
    if v is not None:
        i = positions[0] if positions else len(a)
        a[i:i] = [target, str(v)]
    cfg["args"] = a
    for name in flags:
        mine = user_args.set_flag(mine, name, None)
    mine = user_args.set_flag(mine, target, v)
    if mine:
        cfg[user_args.USER_KEY] = mine
    else:
        cfg.pop(user_args.USER_KEY, None)
    if user_args.WRITTEN_KEY in cfg:
        cfg[user_args.WRITTEN_KEY] = list(a)


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    shutil.copyfile(path, bak)
    _atomic_mod.write_text(path, json.dumps(cfg, indent=1))
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
