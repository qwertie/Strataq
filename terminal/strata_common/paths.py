"""Where Strata's folders are, one rule for every part of Strata.

Per-user state: POSIX keeps $XDG_STATE_HOME (default ~/.local/state) under ``strata/``. Windows has no such place:
state goes to ``%LOCALAPPDATA%\\Strata``.

A source checkout keeps the Terminal (setup.py, strata.py, the Python packages) in ``terminal/`` and the engine's
sources in ``engine/``, as upstream Strata does since 0.2.16. A checkout made before that move has both at its top,
and an installed Terminal has no engine sources at all.
"""

from __future__ import annotations

import os
from pathlib import Path


def state_base(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    """The folder that holds Strata's per-user state: runtime/, tuning/, time-skip/."""
    environ = os.environ if environ is None else environ
    windows = os.name == "nt" if windows is None else windows
    home = Path.home() if home is None else home
    if windows:
        local = environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(local) / "Strata"
    return Path(environ.get("XDG_STATE_HOME") or str(home / ".local" / "state")) / "strata"


def find_engine_source(terminal: Path) -> Path:
    """Gets the folder that holds the engine's CMakeLists.txt, given the Terminal's folder (the one with setup.py):
    engine/ beside it in a source checkout, else `terminal` itself (an older checkout, or an installed Terminal,
    which has no engine sources)."""
    beside = terminal.parent / "engine"
    return beside if terminal.name == "terminal" and (beside / "CMakeLists.txt").is_file() else terminal


def find_strata_folder(terminal: Path) -> Path:
    """Gets the folder a person sees as their Strata, given the Terminal's folder: the checkout around `terminal`,
    else `terminal` itself. The default data folder, Strata-data, is placed beside it."""
    return terminal.parent if find_engine_source(terminal) != terminal else terminal


def find_checkout(terminal: Path) -> Path | None:
    """Gets the git checkout that the Terminal in `terminal` runs from, or None for an installed Terminal or a
    release archive."""
    folder = find_strata_folder(terminal)
    return folder if (folder / ".git").exists() else None
