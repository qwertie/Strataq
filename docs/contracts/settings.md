# Listing an engine's settings

`strata-qwen4 --list-settings` (and the same for `strata-ds41`, `strata-nemochonk` and `strata-glimmer`) prints the settings that engine
reads and ends, before it touches a GPU or a model. The list is
[`engine/src/common/settings_list.cpp`](../../engine/src/common/settings_list.cpp): the engine's own settings and the
shared ones, without retired ones. The app's model configuration editor shows them under "Advanced settings".

Each line on stdout is one setting, its fields separated by tabs:

```text
ds4-async-t	int	default	0	Sets the largest decode window, in rows, that runs on the async path. Default 8. ...	8
```

1. The name. The command-line option is `--<name>` and the environment variable `STRATA_<NAME>` (upper case, `_`
   for `-`); the command line wins.
2. The kind: `switch` (`1` on, `0` off; a bare `--<name>` is on), `int`, `number` or `text`.
3. The status: `default` (the normal path), `opt-in` (off unless set), `rollback` (takes a newer default back),
   `experimental` (another code path or tuning knob, for measuring) or `debug` (prints, traces, dumps and checks).
4. `1` if the setting can change while the engine runs, else `0`. The paged engines' `set` takes it
   by its name (or an alias of it in the list), and their memory report's `SETTINGS` line gives its value under
   that name ([memory.md](memory.md)).
5. What it does and its default, in one or two sentences.
6. The default as short text, for the app's model configuration editor: a value such as `8`, or a few words where
   the engine works it out, such as `per card`. Empty for a setting whose default only the description gives. Where
   engines differ, each lists its own (`draft-rule`: `speculative` in strata-ds41, `exact` in the others).

An engine older than this option prints nothing on stdout for it.
