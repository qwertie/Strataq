"""Checks that engine code reads and changes settings only through strata::settings() (docs/ARCHITECTURE.md, "One
settings reader"): no getenv, no environment writes and no readers of the old env.hpp in src/ or include/.

    python -m pytest tests/architecture
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP_SUFFIXES = {".cpp", ".cc", ".c", ".hpp", ".h", ".inc", ".inl", ".cu", ".cuh"}
# Calls that read or change the environment directly, and the readers and writers of the old env.hpp
ENV_CALL = re.compile(r"(?<![\w.>])(?:std::|::)?(?:strata::platform::)?"
                      r"(getenv|secure_getenv|_dupenv_s|_putenv_s|_putenv|"
                      r"putenv|setenv|unsetenv|env_text|is_env_on|is_env_off|env_int|env_i64|env_double|env_tri|"
                      r"set_env|unset_env)\s*\(")
COMMENT_OR_STRING = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"|'
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|(?<!\w)(?:u8|[uUL])?\'(?:\\.|[^\'\\\n])*\'', re.DOTALL)
# The reader itself
READER = {"include/strata/base/settings.hpp", "include/strata/base/platform/env.hpp"}
# Tests, parity and bench programs have their own knobs; src/split/ is sFNX, a separate third-party program
EXEMPT_NAME = re.compile(r"_(test|parity|bench|screen)\.(cpp|cu)$")
EXEMPT_FOLDERS = ("src/split/",)
# Files still to convert in step D-3 (docs/REFACTOR_PLAN.md#d-3-one-settings-reader). Remove each once it is.
NOT_YET_CONVERTED = {
    # DeepSeek V4.1
    "src/models/deepseekv41/ds4_checkpoints.cu",
    "src/models/deepseekv41/ds4_cpu_lane.cu",
    "src/models/deepseekv41/ds4_engram_io.hpp",
    "src/models/deepseekv41/ds4_experts_rule.hpp",
    "src/models/deepseekv41/ds4_gg_cpu.cpp",
    "src/models/deepseekv41/ds4_gguf.cu",
    "src/models/deepseekv41/ds4_gguf_cpu.cpp",
    "src/models/deepseekv41/ds4_iq.cu",
    "src/models/deepseekv41/ds4_iq_hip.inc",
    "src/models/deepseekv41/ds4_iq_hip_r.inc",
    "src/models/deepseekv41/ds4_kernels.cu",
    "src/models/deepseekv41/ds4_launch.h",
    "src/models/deepseekv41/ds4_load.cu",
    "src/models/deepseekv41/ds4_model.cu",
    "src/models/deepseekv41/ds4_model_impl.hpp",
    "src/models/deepseekv41/ds4_pool.hpp",
    "src/models/deepseekv41/ds4_prefill.cu",
    "src/models/deepseekv41/ds4_tq.cu",
    "src/models/deepseekv41/ds4_verify.cu",
    "src/models/deepseekv41/vendor/exl3.cu",
    "src/models/deepseekv41/vendor/exl3_cpu.cpp",
    # Qwen3.6
    "src/models/qwen36/q36_engine.cu",
}


def test_settings_are_read_through_the_reader():
    problems = [f"{rel}: {call}" for rel, call in find_env_calls() if rel not in NOT_YET_CONVERTED]
    assert not problems, "read settings with strata::settings() (include/strata/base/settings.hpp):\n" + "\n".join(
        problems)


def test_not_yet_converted_files_still_need_it():
    assert not NOT_YET_CONVERTED - {rel for rel, call in find_env_calls()}, "remove these from NOT_YET_CONVERTED"


def test_rule_catches_calls():
    found = lambda text: [m.group(1) for m in ENV_CALL.finditer(COMMENT_OR_STRING.sub(" ", text))]
    assert found('const char* v = std::getenv("X");') == ["getenv"]
    assert found('if (strata::platform::is_env_on("X")) set_env("Y", "1");') == ["is_env_on", "set_env"]
    assert found('settings().is_on("X", false); s.text("getenv(");  // getenv("X")') == []
    assert found("my_getenv(x); obj.setenv(x);") == []
    assert found('auto s = R"tag("getenv(x))tag"; getenv("X");') == ["getenv"]
    assert found('char c = \'"\'; getenv("X");') == ["getenv"]
    assert found('get/* separate tokens */env("X");') == []
    assert found("int n = 1'000; getenv(x); int m = 2'000;") == ["getenv"]


def find_env_calls():
    """Yields (file relative to the repository, call) for each direct environment call outside the exemptions."""
    for top in ("src", "include"):
        for path in sorted((ROOT / top).rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if (path.suffix not in CPP_SUFFIXES or rel in READER or EXEMPT_NAME.search(rel)
                    or rel.startswith(EXEMPT_FOLDERS)):
                continue
            text = COMMENT_OR_STRING.sub(" ", path.read_text(encoding="utf-8", errors="replace"))
            for call in sorted({m.group(1) for m in ENV_CALL.finditer(text)}):
                yield rel, call
