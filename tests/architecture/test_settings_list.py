"""Checks the list of settings (src/common/settings_list.cpp) against the code that reads them (docs/ARCHITECTURE.md,
"One settings reader").

Fails when engine code reads a setting the list does not have, when the list has one that no code reads (unless it is
Retired), when an alias is unsound, when a setting is read as a kind other than the listed one, when its owner is not the code that reads it, when
engine code names a setting by its environment variable, when a setting has the name of an engine's own command-line
option, or when the list of names that other Strata programs use is out of step with their code.

    python -m pytest tests/architecture
"""
from __future__ import annotations

import collections
import functools
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIST = ROOT / "src" / "common" / "settings_list.cpp"
CPP_SUFFIXES = {".cpp", ".cc", ".c", ".hpp", ".h", ".inc", ".inl", ".cu", ".cuh"}
# Engine code, its tests included; src/split/ is sFNX, a separate third-party program
CODE_FOLDERS = ("src/", "include/", "tests/")
SKIP_FOLDERS = ("src/split/",)
TEST_NAME = re.compile(r"(^tests/|_(test|parity|bench|screen)\.(cpp|cu)$)")
COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.DOTALL)
STRING = re.compile(r'"((?:\\.|[^"\\\n])*)"')
# An engine's own option: compared with an argument, or the first item of an option table's entry
OPTION = re.compile(r'(?:==\s*|\{\s*)"--([a-z0-9-]+)"')
READ = re.compile(r'(?:(?:\.|->)\s*(is_on|tri|int_or|i64_or|double_or|text)|'
                  r'\b(sm75_switch|is_kernel_setting_on|get_kernel_setting_int))\(\s*"([^"]+)"')
KIND_OF_READER = {"is_on": "Switch", "tri": "Switch", "int_or": "Int", "i64_or": "Int", "double_or": "Number",
                  "text": "Text", "sm75_switch": "Switch", "is_kernel_setting_on": "Switch",
                  "get_kernel_setting_int": "Int"}
ENTRY = re.compile(r'^\s*\{"([^"]+)",\s*(\w+),\s*(\w+),\s*(\w+),', re.MULTILINE)
ALIAS = re.compile(r'^\s*\{"([^"]+)",\s*"([^"]+)",\s*(true|false)(?:,\s*(\w+))?\},', re.MULTILINE)
OWNER_FOLDERS = {"src/models/qwen38/": "Qwen38", "include/strata/models/qwen38/": "Qwen38",
                 "src/models/deepseekv41/": "DSV41", "include/strata/models/deepseekv41/": "DSV41",
                 "src/models/qwen36/": "Qwen36", "include/strata/models/qwen36/": "Qwen36"}
# Text that has the form of a variable name but is not a setting: the first word of a tuning file
NOT_SETTINGS = {"STRATA_HIPBLASLT_TUNING_V1", "STRATA_ROCBLAS_TUNING_V1"}
# Where the other Strata programs are: they pass their settings to the engines they start through the environment
OTHER_CODE_SUFFIXES = (".py", ".mjs", ".js", ".cjs", ".ts", ".rs", ".sh", ".ps1", ".bat", ".cmd")
OTHER_TEST_NAME = re.compile(r"(^|/)(tests?|node_modules|__pycache__)/|(^|/)(test_[^/]*|conftest\.py|[^/]*_test\.py|"
                             r"[^/]*\.(test|spec)\.m?js)$")
# Records and third-party code, which start no engine
OLD_RECORDS = ("third_party/", "bench/results/", "history/")
VARIABLE = re.compile(r"(?:STRATA|DS4)_[A-Z0-9_]+(?![A-Z0-9_])")
# Engine options that share a name with a setting that means something else; each waits for a rename the owner approves
PENDING_RENAME: set[str] = set()


def test_code_reads_only_listed_settings():
    missing = sorted(set(find_reads()) - set(find_listed()))
    assert not missing, "add these to src/common/settings_list.cpp: " + ", ".join(missing)


def test_listed_settings_are_read():
    unused = sorted(name for name, (_, _, status) in find_listed().items()
                    if status != "Retired" and name not in find_reads())
    assert not unused, "no code reads these settings (remove them or mark them Retired): " + ", ".join(unused)


def test_kinds_match_the_list():
    # a text read beside a typed one is allowed: a keyword checked first, or the value in a message
    listed = find_listed()
    bad = []
    for name, sites in sorted(find_reads().items()):
        kinds = {kind for kind, _ in sites}
        if name in listed and (kinds - {"Text"} - {listed[name][0]} or kinds == {"Text"} != {listed[name][0]}):
            bad.append(f"{name} is listed as {listed[name][0]}, read as " + ", ".join(sorted(kinds)))
    assert not bad, "\n".join(bad)


def test_owners_match_the_code():
    listed = find_listed()
    bad = [f"{name}: listed {listed[name][1]}, read by {owner}" for name, owner in sorted(find_owners().items())
           if name in listed and listed[name][1] != owner]
    assert not bad, "\n".join(bad)


def test_engine_code_names_settings_by_name():
    bad = sorted({f"{rel}: {text}" for rel, text in find_strings() if not TEST_NAME.search(rel)
                  and re.fullmatch(r"(STRATA|DS4)_[A-Z0-9_]+", text) and text not in NOT_SETTINGS})
    assert not bad, "name these settings as the reader does (\"gpu-experts-only\", not its variable):\n" + "\n".join(bad)


def test_no_setting_is_an_engine_option():
    # (take_setting_args leaves a Retired setting's name to the engine's own option of that name)
    live = {name for name, (_, _, status) in find_listed().items() if status != "Retired"}
    clash = sorted(live & find_options() - PENDING_RENAME)
    assert not clash, "these settings have the name of an engine's own option; read the setting instead: " + \
        ", ".join(clash)


def test_other_programs_names_are_listed():
    # (an alias of a listed setting is one of its names, as report_unknown_settings takes it)
    listed = set(find_listed()) | {alias for alias, primary, _ in find_aliases() if primary in find_listed()}
    # an old DS4_* name of a setting (STRATA_DS4_*) that other programs clean up: the start-up line names it
    want = {get_setting_name(v) for v in find_other_code_variables()
            if not (v.startswith("DS4_") and get_setting_name("STRATA_" + v) in listed)} - listed
    have = set(find_other_programs_names())
    assert want == have, f"kOtherPrograms in {LIST.name}: add {sorted(want - have)}, remove {sorted(have - want)}"


def test_aliases_are_sound():
    listed, options = set(find_listed()), find_options()
    aliases = find_aliases()
    names = [name for name, _, _ in aliases]
    bad = sorted({n for n in names if names.count(n) > 1} | (set(names) & listed))
    assert not bad, "an alias may not repeat or be a setting's name: " + ", ".join(bad)
    lost = sorted(f"{n} -> {p}" for n, p, convert in aliases
                  if p not in listed and (p not in options or convert))
    assert not lost, ("aliases of nothing (neither a listed setting nor an engine option; one that converts its "
                      "value must stand for a setting): " + ", ".join(lost))


def test_name_rule():
    assert get_setting_name("STRATA_GPU_EXPERTS_ONLY") == "gpu-experts-only"
    assert get_setting_name("STRATA_API_KEY_") == "api-key-"
    assert get_setting_name("DS4_CHUNK") == "DS4_CHUNK"


def get_setting_name(variable: str) -> str:
    """Gets the setting that environment variable `variable` holds, as include/strata/base/settings.hpp names it, or
    `variable` for a name that does not follow the rule; a trailing '_' (a prefix of names) stays as '-'."""
    if not variable.startswith("STRATA_"):
        return variable
    return variable[7:].lower().replace("_", "-")


def find_listed() -> dict[str, tuple[str, str, str]]:
    """Gets each listed setting's (kind, owner, status) by name."""
    return {m[1]: (m[2], m[3], m[4]) for m in ENTRY.finditer(LIST.read_text(encoding="utf-8"))}


def find_aliases() -> list[tuple[str, str, str | None]]:
    """Gets (alias, primary, conversion function or None) for each entry of kAliases."""
    return [(m[1], m[2], None if m[4] in (None, "nullptr") else m[4])
            for m in ALIAS.finditer(LIST.read_text(encoding="utf-8"))]


@functools.cache
def find_options() -> set[str]:
    """Gets the names of the options the engines parse themselves, without the "--"."""
    return {m[1] for rel, text in read_code() if not TEST_NAME.search(rel) for m in OPTION.finditer(text)}


def find_other_programs_names() -> list[str]:
    """Gets the names in kOtherPrograms, the list of names that other Strata programs use."""
    text = LIST.read_text(encoding="utf-8")
    block = text[text.index("kOtherPrograms[] = {"):]
    return re.findall(r'"([^"]+)"', block[:block.index("};")])


@functools.cache
def find_reads() -> dict[str, list[tuple[str, str]]]:
    """Gets, by setting name, each read through strata::settings() in the code as (kind, file)."""
    reads = collections.defaultdict(list)
    for rel, text in read_code():
        for m in READ.finditer(text):
            name = get_setting_name(m[3])
            if re.fullmatch(r"[a-z0-9-]+", name):
                reads[name].append((KIND_OF_READER[m[1] or m[2]], rel))
    return reads


@functools.cache
def find_owners() -> dict[str, str]:
    """Gets the owner of each setting the code reads: the one model family whose code reads it, Shared when more than
    one or shared code reads it, Tests when only tests do."""
    owners = {}
    for name, sites in find_reads().items():
        engine = {next((o for f, o in OWNER_FOLDERS.items() if rel.startswith(f)), "Shared")
                  for _, rel in sites if not TEST_NAME.search(rel)}
        owners[name] = "Tests" if not engine else engine.pop() if len(engine) == 1 else "Shared"
    return owners


@functools.cache
def find_strings() -> list[tuple[str, str]]:
    """Gets (file, text) for each string literal in the code outside comments."""
    return [(rel, m[1]) for rel, text in read_code() for m in STRING.finditer(text)]


@functools.cache
def read_code() -> list[tuple[str, str]]:
    """Gets (file, text without comments) for each C++ file of the engines and their tests, but the list itself."""
    out = []
    for rel in git_files(*CODE_FOLDERS):
        path = ROOT / rel
        if path.suffix in CPP_SUFFIXES and not rel.startswith(SKIP_FOLDERS) and path != LIST and path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            out.append((rel, COMMENT.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)))
    return out


@functools.cache
def find_other_code_variables() -> set[str]:
    """Gets the STRATA_* and DS4_* names in the code of the other Strata programs (the server, the Terminal, the app,
    setup), leaving out their tests."""
    out = set()
    for rel in git_files("."):
        if rel.endswith(OTHER_CODE_SUFFIXES) and not rel.startswith(CODE_FOLDERS + OLD_RECORDS) and \
                not OTHER_TEST_NAME.search(rel) and (ROOT / rel).exists():
            out.update(VARIABLE.findall((ROOT / rel).read_text(encoding="utf-8", errors="replace")))
    return out


def git_files(*folders: str) -> list[str]:
    return subprocess.run(["git", "ls-files", *folders], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.splitlines()
