"""The explicit path edits of move_top_level.py: code that computes a root or names a moved entry in a way the
script's general rewrites cannot know.

EDITS: (file AFTER the move, old text, new text, expected count): exact replacements.
REGEX_EDITS: (glob over the files AFTER the move, regex, replacement, minimum total count over the glob).
PATH_SPANS: (file AFTER the move, start text, end text, minimum count): quoted repository paths between the two texts
are written as their new paths.
"""
EDITS = []
REGEX_EDITS = []
PATH_SPANS = []


def rep(path, old, new, count=1):
    """Adds an exact replacement of `old` by `new` in `path`, which must match `count` times."""
    EDITS.append((path, old, new, count))


# --------------------------------------------------------------------------------------------------------------- CI
rep(".github/workflows/backends.yml", "cmake --preset ", "cmake -S engine --preset ", 2)
rep(".github/workflows/terminal-minimal-server.yml",
    "      - name: Run full server suite without terminal packages\n",
    "      - name: Run full server suite without terminal packages\n        working-directory: terminal\n")
# check.yml and snapshot.yml have CRLF line ends: the lines added to them do too
for f, count in [("check.yml", 4), ("snapshot.yml", 3)]:
    rep(".github/workflows/" + f, "requirements*.txt", "terminal/requirements*.txt", count)
    rep(".github/workflows/" + f, "      - serve/**",
        "      - terminal/strata_server/**\r\n      - terminal/strata_base/**\r\n      - terminal/strata_common/**", 2)
rep(".github/workflows/check.yml", "      - tests/**",
    "      - engine/tests/**\r\n      - terminal/tests/**", 2)
REGEX_EDITS.append((".github/workflows/check.yml", r"(?m)^      - tools/check\r$",
                    "      - tools/check\r\n      - tools/test_*.py\r", 2))
for path in ["llama.cpp", "*.zip"]:
    rep(".gitignore", "/engine/third_party/" + path + "\n",
        "/engine/third_party/" + path + "\n/terminal/third_party/" + path + "\n/third_party/" + path + "\n")

rep("terminal/tools/test_setup_amd.py",
    '        src = (Path(setup.__file__).resolve().parent / "src/models/qwen38/model.cpp").read_text(encoding="utf-8")',
    '        src = (setup.find_engine_source(Path(setup.__file__).resolve().parent) /\n'
    '               "src/models/qwen38/model.cpp").read_text(encoding="utf-8")')
rep("terminal/tools/test_setup_amd.py",
    '        self.assertIn("STRATA_KV_HOST_DMA", (Path(setup.__file__).resolve().parent / '
    '"src/models/qwen38/prefill/prefill.cpp").read_text(encoding="utf-8"))',
    '        engine = setup.find_engine_source(Path(setup.__file__).resolve().parent)\n'
    '        self.assertIn("STRATA_KV_HOST_DMA",\n'
    '                      (engine / "src/models/qwen38/prefill/prefill.cpp").read_text(encoding="utf-8"))')

rep("terminal/tools/strata_bench.py", 'from strata_common import cfg_paths  # noqa: E402',
    'from strata_common import cfg_paths  # noqa: E402\n'
    'from strata_common.paths import find_engine_source  # noqa: E402')
rep("terminal/tools/strata_bench.py",
    '        m = re.search(r"project\\(strata VERSION ([\\d.]+)", '
    '(ROOT.parent / "engine" / "CMakeLists.txt").read_text(encoding="utf-8"))',
    '        m = re.search(r"project\\(strata VERSION ([\\d.]+)",\n'
    '                      (find_engine_source(ROOT) / "CMakeLists.txt").read_text(encoding="utf-8"))')

# ------------------------------------------------------------------------------------- scripts that moved into tools/
# They run the Terminal's Python, which lives in terminal/ now (with its .venv)
rep("tools/BENCH.bat", 'cd /d "%~dp0"', 'cd /d "%~dp0..\\terminal"')
rep("tools/bench.sh", 'cd "$(dirname "$0")" || exit 1', 'cd "$(dirname "$0")/../terminal" || exit 1')

# ------------------------------------------------------------------------------------------------------- tools/check
rep("tools/check", 'ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))',
    'ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n'
    'TERMINAL = os.path.join(ROOT, "terminal")\nENGINE = os.path.join(ROOT, "engine")')
rep("tools/check", "        rc, _ = run_cmd(cmd, ROOT, env, max(30, t - (time.time() - t0)), log)",
    "        rc, _ = run_cmd(cmd, ENGINE, env, max(30, t - (time.time() - t0)), log)")
rep("tools/check", '"--output-junit", junit], ROOT, env,', '"--output-junit", junit], ENGINE, env,')
rep("tools/check", 'step_pytest("py-optional", ["terminal/tools/dsv41", "terminal/tools/trellis"])',
    'step_pytest("py-optional", ["terminal/tools/dsv41", "terminal/tools/trellis"], cwd=TERMINAL)')
rep("tools/check", 'step_pytest("py-tests", ["tests"], ["--ignore=" + os.path.join(ROOT, "terminal", "tests", "snapshot")])',
    'step_pytest("py-tests", ["terminal/tests"], ["--ignore=" + os.path.join(ROOT, "terminal", "tests", "snapshot")],\n'
    '                         cwd=TERMINAL)')
rep("tools/check", 'step_pytest("py-serve", ["serve"])', 'step_pytest("py-serve", ["terminal/strata_server"], cwd=TERMINAL)')
rep("tools/check", 'step_pytest("py-tools", ["terminal/tools/test_*.py"])',
    'step_pytest("py-tools", ["terminal/tools/test_*.py", "tools/test_*.py"], cwd=TERMINAL)')
rep("tools/check", 'step_pytest("snapshot", ["terminal/tests/snapshot"])',
    'step_pytest("snapshot", ["terminal/tests/snapshot"], cwd=TERMINAL)')
rep("tools/check", "  py-tests        pytest tests/   (", "  py-tests        pytest terminal/tests/   (")
rep("tools/check", "  py-serve        pytest serve/", "  py-serve        pytest terminal/strata_server/")
rep("tools/check", '%s: terminal/tools/%s is not in this checkout', '%s: tools/%s is not in this checkout')
rep("tools/check", "  py-tools        pytest terminal/tools/test_*.py", "  py-tools        pytest terminal/tools/test_*.py tools/test_*.py")
# the CUDA toolkit's bin/ is not the Terminal's
rep("tools/check_cuda_spills.py", "toolkit's cuobjdump when terminal/bin/ is not on PATH", "toolkit's cuobjdump when bin/ is not on PATH")
rep("tools/check_cuda_spills.py", "the CUDA toolkit's terminal/bin/ on PATH", "the CUDA toolkit's bin/ on PATH")

rep("tools/check_vendored.py", 'TREE = os.path.join("third_party", "strata-ggml")',
    'TREE = os.path.join("engine", "third_party", "strata-ggml")')

# ------------------------------------------------------------------------------------------- tools/settings_register.py
rep("tools/settings_register.py", 'ENGINE_DIRS = ("src", "include")', 'ENGINE_DIRS = ("engine/src", "engine/include")')
rep("tools/settings_register.py", 'LAUNCH_PATHS = ("strata_control", "strata_cli", "terminal/setup.py", "serve")',
    'LAUNCH_PATHS = ("terminal/strata_control", "terminal/strata_cli", "terminal/setup.py", "terminal/strata_server")')
rep("tools/settings_register.py", 'b == "terminal/conftest.py"', 'b == "conftest.py"')
REGEX_EDITS.append(("tools/settings_register.py", r'"src/core/', '"engine/src/core/', 3))
# the benchmark results moved under docs/: they are records, not the documentation of a setting
rep("tools/settings_register.py", "    for p in _files(DOC_PATHS, (\".md\",)):\n        rel = _rel(p)\n",
    "    for p in _files(DOC_PATHS, (\".md\",)):\n        rel = _rel(p)\n        if rel.startswith(\"docs/bench-results/\"):\n"
    "            continue\n")
# the history of each setting goes back past the move: the old folders too, and renames (-M) are not changes
rep("tools/settings_register.py",
    '    out = _git("log", "--reverse", "--no-color", "-U0", "--format=@@C %H %cs", "-G", "STRATA_[A-Z0-9_]+", "-p", "--", *ENGINE_DIRS)',
    '    out = _git("log", "--reverse", "--no-color", "-M", "-U0", "--format=@@C %H %cs", "-G", "STRATA_[A-Z0-9_]+", "-p",\n'
    '               "--", *ENGINE_DIRS, *OLD_ENGINE_DIRS)')
rep("tools/settings_register.py", 'ENGINE_DIRS = ("engine/src", "engine/include")',
    'ENGINE_DIRS = ("engine/src", "engine/include")\nOLD_ENGINE_DIRS = ("src", "include")      # before the move to engine/: for the history')

# ------------------------------------------------------------------------------------------------ tools/test_layering.py
# It moved from tests/architecture/ to tools/: it reads the engine in engine/ and the Python packages in terminal/, and
# names each file relative to its own part, as before the move (KNOWN_UPWARD_* keep their keys)
rep("tools/test_layering.py", "ROOT = Path(__file__).resolve().parents[2]",
    'REPO = Path(__file__).resolve().parents[1]\nENGINE = REPO / "engine"\nTERMINAL = REPO / "terminal"')
rep("tools/test_layering.py", "    python -m pytest tests/architecture", "    python -m pytest tools/test_layering.py")
rep("tools/test_layering.py", 'TOOL_MODULES = {path.stem for path in (ROOT / "tools").glob("*.py")}',
    'TOOL_MODULES = {path.stem for path in (TERMINAL / "tools").glob("*.py")}')
rep("tools/test_layering.py", 'problems = [f"{path.relative_to(ROOT).as_posix()}: {problem}" for path, own, problem',
    'problems = [f"{path.relative_to(ENGINE).as_posix()}: {problem}" for path, own, problem')
rep("tools/test_layering.py", 'for root in (ROOT / "src/core", ROOT / "include/strata/core"):',
    'for root in (ENGINE / "src/core", ENGINE / "include/strata/core"):')
rep("tools/test_layering.py", 'problems.append(f"{path.relative_to(ROOT).as_posix()}: includes strata/{target}")',
    'problems.append(f"{path.relative_to(ENGINE).as_posix()}: includes strata/{target}")')
rep("tools/test_layering.py", "        name = path.relative_to(ROOT).as_posix()", "        name = path.relative_to(TERMINAL).as_posix()")
rep("tools/test_layering.py", "    upward = {path.relative_to(ROOT).as_posix() for package, path",
    "    upward = {path.relative_to(TERMINAL).as_posix() for package, path")
rep("tools/test_layering.py", 'for base in (ROOT / "src", ROOT / "include" / "strata"):',
    'for base in (ENGINE / "src", ENGINE / "include" / "strata"):')
rep("tools/test_layering.py", 'for path in sorted(p for p in (ROOT / package).rglob("*.py")',
    'for path in sorted(p for p in (TERMINAL / package).rglob("*.py")')

# ------------------------------------------------------------------------------- the engine's build: code outside engine/
# the picture reader (terminal/tools/vision), the trellis encoder (terminal/tools/trellis), the HIP tuning programs
# (terminal/tools/hip), the fixture generator and the repository checks are built or run by the engine's CMake files
rep("engine/cmake/backends/hip.cmake", "${CMAKE_CURRENT_SOURCE_DIR}/tools/vision/*.cu)",
    "${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/vision/*.cu)")
rep("engine/cmake/strata_gpu_engine.cmake", "add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)",
    "add_executable(tune_hipblaslt ../terminal/tools/hip/tune_hipblaslt.cpp)")
rep("engine/cmake/strata_gpu_engine.cmake", "add_executable(tune_rocblas tools/hip/tune_rocblas.cpp)",
    "add_executable(tune_rocblas ../terminal/tools/hip/tune_rocblas.cpp)")
rep("engine/cmake/strata_gpu_engine.cmake", "${_ds4}/ds4_gg_cpu.cpp tools/trellis/tqenc.cpp)",
    "${_ds4}/ds4_gg_cpu.cpp ../terminal/tools/trellis/tqenc.cpp)", 2)
rep("engine/cmake/strata_gpu_engine.cmake", '"${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"',
    '"${CMAKE_CURRENT_SOURCE_DIR}/../terminal/.venv/bin/python"')
rep("engine/cmake/strata_gpu_engine.cmake", '"${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"',
    '"${CMAKE_CURRENT_SOURCE_DIR}/../terminal/.venv/Scripts/python.exe"')
rep("engine/cmake/strata_gpu_engine.cmake", "${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py",
    "${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/iq_fixture.py")
rep("engine/cmake/backends/cpu.cmake", "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py",
    "${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_isa_guard.py", 2)
rep("engine/cmake/backends/cuda.cmake", "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_cuda_spills.py",
    "${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_cuda_spills.py")
rep("engine/tests/dsv41/tq_expert_test.cpp", '#include "../../tools/trellis/tqenc.hpp"',
    '#include "../../../terminal/tools/trellis/tqenc.hpp"')
rep("terminal/tools/hip/tune_hipblaslt.cpp", '#include "../../include/strata/common/kernels/bf16_bits.hpp"',
    '#include "../../../engine/include/strata/common/kernels/bf16_bits.hpp"')

# ------------------------------------------------------------------------------------------------- the release builds
# build scripts one level deeper: the checkout is ../.. now; the engine is configured from engine/, and llama.cpp is
# where setup downloads it (terminal/third_party/llama.cpp)
for f in ["build_dsv41_cuda.sh", "build_dsv41_hip_linux.sh", "build_hip_linux.sh"]:
    rep("tools/packaging/" + f, '$(cd "$(dirname "$0")/.." && pwd)', '$(cd "$(dirname "$0")/../.." && pwd)')
rep("tools/packaging/build_cuda_linux.sh", 'repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)',
    'repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)')
rep("tools/packaging/build_cuda_linux.sh", '"$repo/third_party/llama.cpp"', '"$repo/terminal/third_party/llama.cpp"', 2)
rep("tools/packaging/build_cuda_linux.sh", "project([^)]*terminal/VERSION[[:space:]]", "project([^)]*VERSION[[:space:]]")
rep("tools/packaging/build_dsv41_cuda.sh", '-S "$SRC" -B', '-S "$SRC/engine" -B')
rep("tools/packaging/build_dsv41_windows.bat", 'if "%SRCD%"=="" set "SRCD=%~dp0.."', 'if "%SRCD%"=="" set "SRCD=%~dp0..\\.."')
rep("tools/packaging/build_dsv41_windows.bat", 'if exist "%SRCD%\\CMakeLists.txt" (', 'if exist "%SRCD%\\engine\\CMakeLists.txt" (')
rep("tools/packaging/build_dsv41_windows.bat", 'cmake -G Ninja -S "%SRCD%" -B', 'cmake -G Ninja -S "%SRCD%\\engine" -B')
rep("tools/packaging/build_vision_windows.bat", 'for %%I in ("%~dp0..") do set "SRC=%%~fI"',
    'for %%I in ("%~dp0..\\..") do set "SRC=%%~fI"')
rep("tools/packaging/build_vision_windows.bat", 'set "STRATA_GGML_DIR=%SRC%\\third_party\\llama.cpp"',
    'set "STRATA_GGML_DIR=%SRC%\\terminal\\third_party\\llama.cpp"')
rep("tools/packaging/build_vision_windows.bat", "the llama.cpp checkout (default third_party\\llama.cpp)",
    "the llama.cpp checkout (default terminal\\third_party\\llama.cpp)")
REGEX_EDITS.append(("tools/packaging/*.sh", r"(cmake[^\n]*? -S )\.(?=[ \\\n])", r"\1engine", 4))
rep("terminal/tools/dsv41/build_hip_linux.sh", 'SRC="$(cd "$(dirname "$0")/../.." && pwd)"',
    'SRC="$(cd "$(dirname "$0")/../../.." && pwd)"')
rep("terminal/tools/dsv41/build_hip_linux.sh", 'cmake -S "$SRC" -B', 'cmake -S "$SRC/engine" -B')

# the packaging scripts: ROOT is the Terminal's source tree (the same layout as its archive), REPO the checkout
TERM_ROOT = ('REPO = Path(__file__).resolve().parents[2]\n'
             'ROOT = REPO / "terminal"          # the Terminal\'s source tree: the same layout as its archive')
for f in ["feed_tool.py", "lock_wheels.py", "make_local_feed.py", "make_model_release.py", "monitor_bundle.py",
          "package_engine.py", "package_terminal.py", "stage_tuning.py"]:
    rep("tools/packaging/" + f, "ROOT = Path(__file__).resolve().parents[1]", TERM_ROOT)
for f in ["binary_deps.py", "smoke_terminal.py"]:
    rep("tools/packaging/" + f, "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))",
        'sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal"))')
for f in ["package_terminal.py", "lock_wheels.py"]:
    rep("tools/packaging/" + f, 'LOCKS = ROOT / "packaging" / "locks"', 'LOCKS = REPO / "tools" / "packaging" / "locks"')
rep("tools/packaging/make_local_feed.py", 'sys.path.insert(0, str(ROOT / "packaging"))',
    'sys.path.insert(0, str(REPO / "tools" / "packaging"))')
rep("tools/packaging/make_local_feed.py", 'text = (ROOT / "packaging" / name).read_text',
    'text = (REPO / "tools" / "packaging" / name).read_text')
rep("tools/packaging/monitor_bundle.py", "shutil.copyfile(ROOT / LICENSE_NOTICE, stage / LICENSE_NOTICE)",
    "shutil.copyfile(REPO / LICENSE_NOTICE, stage / LICENSE_NOTICE)")
rep("tools/packaging/package_terminal.py", "            src = ROOT / item\n", "            src = source_of(item)\n")
rep("tools/packaging/package_terminal.py", '"lock": {"file": lock.relative_to(ROOT).as_posix()',
    '"lock": {"file": lock.relative_to(REPO).as_posix()')
rep("tools/packaging/package_terminal.py", 'text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")',
    'text = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")')
rep("tools/packaging/package_terminal.py", "\n\ndef _source_version() -> str:",
    '\n\ndef source_of(item: str) -> Path:\n'
    '    """Gets the source of one PAYLOAD item: the archive keeps the Terminal\'s paths, and README.md is the\n'
    '    checkout\'s."""\n'
    '    return (REPO if item == "README.md" else ROOT) / item\n'
    '\n\ndef _source_version() -> str:')

# tests that read files outside terminal/ by a name kept in a table or a helper
rep('terminal/tests/terminal/test_bench_standard.py',
    '            self.assertIn("strata.py bench run", (self.ROOT / name).read_text(encoding="utf-8"))',
    '            self.assertIn("strata.py bench run", (self.ROOT.parent / "tools" / name).read_text(encoding="utf-8"))')
rep('terminal/tests/terminal/test_install_scripts_env.py',
    '            text = (ROOT / name).read_text(encoding="utf-8")',
    '            text = (ROOT.parent / name).read_text(encoding="utf-8")')
rep('terminal/tests/terminal/test_tui2_023_versions.py',
    'first("CMakeLists.txt", ',
    'first("../engine/CMakeLists.txt", ')
rep('terminal/tools/test_cyrillic_paths.py',
    '("START-HERE.bat", "bin/strata.cmd", "bin/strata.ps1")',
    '("../START-HERE.bat", "bin/strata.cmd", "bin/strata.ps1")')
rep('terminal/tools/test_qwen4_intake.py',
    '    return (ROOT / rel).read_text(encoding="utf-8")',
    '    return (ROOT.parent / "engine" / rel).read_text(encoding="utf-8")')
rep('terminal/tests/terminal/test_bundle_imports.py',
    'src, dst = ROOT / item, cls.root / item',
    'src, dst = pt.source_of(item), cls.root / item')
