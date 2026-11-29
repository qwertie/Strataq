# Engine settings

The Terminal and the app choose what your hardware needs, so most people never set one of these. They are for testing
a change, measuring, and working around a problem.

## Where the list is

Every setting the engines read is listed in one place in the code:
[src/common/settings_list.cpp](../src/common/settings_list.cpp). Each line gives the setting's name, the kind of value
it takes, which engine reads it, who it is for and what it does, with its default. The groups are: shared code,
Qwen3.8 (`strata-q38`), DeepSeek V4.1 (`strata-ds41`), Qwen3.6 (`strata-q36`), and tests.

Who a setting is for:

| Status | Meaning |
|---|---|
| Default | part of the normal path: the engine or its per-card defaults set it, or you may tune it |
| OptIn | off unless you set it |
| Rollback | takes a newer default back to the earlier behaviour |
| Experimental | another code path or tuning knob, for measuring |
| Debug | prints, traces, dumps and checks |
| Retired | no longer read; the line says what it did |

Other pages describe a setting where it matters, for example [AMD_HIP.md](AMD_HIP.md) and [DETAILS.md](DETAILS.md).

## How to set one

A setting called `kv-grow` can be given in two ways:

- on the engine's command line: `--kv-grow 1` or `--kv-grow=1`; a switch may also be given alone,
  `--kv-grow`, which turns it on;
- as the environment variable `STRATA_KV_GROW=1`: `STRATA_`, then the name in capitals with `_` for `-`.

When both are given, the command line wins. The engine's own per-card defaults fill only settings that you did not give.
In the Terminal, `strata launch --set NAME=value` puts a variable in the model's run configuration.

A setting or an engine option can also have older names (aliases), listed at the end of the same file, such as
`--native` for `--model`. An alias of a setting works in both ways, as an option and as a variable; an alias of an
engine option works on the command line. An alias whose old name took other units converts its value. A hidden
alias is left out of listings. When two names of one setting are given in the same place, the engine says so; on the
command line the later one wins, in the environment the setting's own name wins.

DeepSeek's settings were called `DS4_<NAME>` until 2026-11-29; they are `ds4-<name>` now, so the variable is
`STRATA_DS4_<NAME>`. An old name has no effect, and the engine names it, with its new name, when it starts.

## Settings that change while the engine runs

Some of the page-pool engines' settings (strata-q38, strata-ds41), such as `rows`, `tokens-min` or `expert-skip-hack`,
are marked live in the list. The Memory panel changes them while the engine runs: the panel sends the setting's name
with `_` for `-` (`expert_skip_hack`), and the engine checks the new value as it checks one given at the start. A change
lasts until the engine ends. The panel's "Save as default" also writes it to the model's run configuration as the
setting's own option (`--expert-skip-hack 3`), which the next start reads.

## Values

- A switch is on with `1` or `Y` and off with `0` or `N`.
- A number is only the number (spaces around it are allowed).
- A word, a list or a path is used as it is.

The engine ignores any other value: it says so once when it first reads the setting, and keeps the default. At start it
also lists any `STRATA_` or `DS4_` variable that no Strata program reads, such as a misspelt or retired name.
