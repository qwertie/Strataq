// src/program/qwen4_main.cpp - strata-qwen4: the Qwen3.8 engine whose conversation lives in a page pool
// (include/strata/models/qwen38/paged_model.hpp).
#include "strata/common/serve/paged_engine.hpp"
#include "strata/models/qwen38/paged_model.hpp"

int main(int argc, char** argv) {
    return strata::serve::run_paged_main("strata-qwen4", strata::qwen38::run_paged_engine, argc, argv);
}
