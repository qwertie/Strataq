# The move to upstream's layout

This folder holds the script that moves the repository's top level into the folders upstream Strata has used since
0.2.16, and the checks used to test the result. The script is adapted from upstream's own (`tools/layout/move_0216.py`,
commit `4058aa782`). Only the top level changes; what is inside the folders stays as it is.

## The layout

| folder | holds |
|---|---|
| `engine/` | the C++/CUDA/HIP engine: `src`, `include`, `cmake`, `third_party`, `CMakeLists.txt`, `CMakePresets.json`, the C++ tests and benches |
| `terminal/` | the Terminal, laid out as it is installed: `strata.py`, `setup.py`, `VERSION`, the Python packages (`strata_base`, `strata_common`, `strata_control`, `strata_server`, `strata_cli`), `bin`, `data`, `ref`, the Python tools (`terminal/tools`) and the Python tests |
| `docs/` | the documentation, the benchmark results (`docs/bench-results`) and the engine protocol (`docs/contracts`) |
| `tools/` | the repository's own checks (`tools/check`, the docs, settings and vendored-code checks, `test_layering.py`), `packaging`, `BENCH.bat`, `bench.sh`, the rest of the benchmarks, this folder |
| `.github/` | CI |

The files people start stay at the top: `START-HERE.bat`, `setup.sh`, `SETUP.bat`, `UPDATE.bat` and `update.sh`. A
checkout run in the new layout carries its old state into `terminal/` once: `START-HERE.bat` and `setup.sh` move
`.venv`, and `setup.py` (`move_over_old_layout`) moves the run configs, the engine it installed, and its downloads.

## Running it

The script moves the tree it lives in, so run a copy of it on a clean checkout. Take the copy from the target branch's
latest layout fix, so that its edit list includes the fixes found after the move:

```sh
git archive <latest layout fix> tools/layout | tar -x -C /tmp      # makes /tmp/tools/layout
python -I /tmp/tools/layout/move_top_level.py .   # git mv, then the path edits; nothing is committed
```

`--plan` prints the moves and stops. `--no-edits` makes only the renames. The script writes `layout-edits.log` (each
edited file and the kind of edit) and `layout-prose.tsv` (paths named in comments and page text, not edited) beside the
checkout. When an explicit edit (`move_top_level_edits.py`) no longer matches, it still makes all the others, then
lists that edit and stops with exit code 3: make the listed edits by hand.

The follow-up commits also edit pages whose text, not just their paths, describes the old layout. The script does
not make those prose edits.

## Bringing a branch across the move

A branch made before the move merges badly into a tree after it: files it adds to `tools/` stay there instead of moving
to `terminal/tools/`, and new code that names an old path merges cleanly and then fails. Instead:

1. Merge the commit before the move into the branch, if it is not there yet.
2. Run the script on the branch (a copy from the latest layout fix, as above) and commit the result.
3. Merge the commit of the move, then the layout fixes after it, into the branch. Both sides made the same renames
   and the same edits, so only real conflicts are left.
4. Run the checks below on the result.

## Checks

Commit the clean tree and the moved tree as two throwaway commits, then:

```sh
python -I checks/path_scan.py <worktree>                 # paths built from pieces: join(here, "..", "tools")
python -I checks/path_scan2.py <worktree> HEAD HEAD~1    # path expressions from a file's place or a root variable
python -I checks/docs_paths.py <worktree> HEAD HEAD~1    # commands and paths in the user-facing pages
```

Each lists paths that existed before the move and do not after it.
