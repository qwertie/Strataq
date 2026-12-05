"""The table of the move to upstream's layout: where each top-level entry of the old layout went.

Used by move_top_level.py, which makes the move, and by tools/loc_report.py, which reports a revision from before the
move in the folders of after it.
"""

REQS = ["requirements.txt", "requirements-build.txt", "requirements-dev.txt", "requirements-monitor.txt",
        "requirements-nvfp4-local.txt"]

#: (old, new) pairs, applied in order.  Directory entries move whole; an entry listed before its parent moves first.
MOVES = []
# --- engine/: everything CMake builds, with the C++ tests and benches
for e in ["src", "include", "cmake", "third_party", "CMakeLists.txt", "CMakePresets.json"]:
    MOVES.append((e, "engine/" + e))
for t in ["core", "cuda", "dsv41", "gdn", "hip", "platform", "prefill", "program"]:
    MOVES.append(("tests/" + t, "engine/tests/" + t))
MOVES.append(("tests/data/native_experts", "engine/tests/data/native_experts"))
for b in ["micro", "gdn_chunk_bench.cpp", "qsa_prompt_attn_sm70_bench.cpp", "test_gfx906_qsa_query_swizzle_guard.py"]:
    MOVES.append(("bench/" + b, "engine/bench/" + b))
# --- docs/
MOVES += [("bench/results", "docs/bench-results"), ("contracts", "docs/contracts")]
# --- tools/ (the repository's own tooling)
MOVES += [("packaging", "tools/packaging"), ("BENCH.bat", "tools/BENCH.bat"), ("bench.sh", "tools/bench.sh"),
          ("tests/architecture/test_layering.py", "tools/test_layering.py")]
# --- terminal/: the Terminal as it is installed (the archive keeps these paths), plus its tools and tests
MOVES += [("bench/prompts", "terminal/bench/prompts")]
for e in ["strata.py", "setup.py", "VERSION", "strata_base", "strata_cli", "strata_common", "strata_control",
          "strata_server", "bin", "conftest.py", "data", "ref"] + REQS:
    MOVES.append((e, "terminal/" + e))
#: The repository checks that stay in tools/ (CI and the docs call them there; none is part of the Terminal)
KEEP_IN_TOOLS = ["layout", "check", "check_links.py", "doc_pages.py", "settings_register.py", "check_vendored.py",
                 "check_cuda_spills.py", "check_isa_guard.py", "loc_report.py", "test_check_links.py",
                 "test_settings_register.py", "test_check_cuda_spills.py", "test_check_isa_guard.py"]
for k in KEEP_IN_TOOLS:
    MOVES.append(("tools/" + k, "tools/" + k))
MOVES.append(("tools", "terminal/tools"))                      # the Python tools (model preparation, tests, checks)
for t in ["snapshot", "terminal", "time_skip", "tuning", "data", "fixtures"]:
    MOVES.append(("tests/" + t, "terminal/tests/" + t))
MOVES += [("bench", "tools/bench")]                            # what is left of bench/ (profile corpus, bench_vs_llama.py)
#: Old entries that the move deletes
REMOVE = []


def moved(path):
    """Gets the new place of an OLD repo-relative path (by the longest matching entry of MOVES), or None if it does
    not move."""
    best = None
    for old, new in MOVES:
        if path == old or path.startswith(old + "/"):
            if best is None or len(old) > len(best[0]):
                best = (old, new)
    if best is None:
        return None
    return best[1] + path[len(best[0]):]
