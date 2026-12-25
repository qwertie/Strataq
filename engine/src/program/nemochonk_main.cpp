// src/program/nemochonk_main.cpp - strata-nemochonk: Mistral 5 Nano (NemoChonk) on the paged engine
// (include/strata/models/nemochonk/paged_model.hpp).
#include "strata/common/serve/paged_engine.hpp"
#include "strata/models/nemochonk/paged_model.hpp"

int main(int argc, char** argv) {
    return strata::serve::run_paged_main("strata-nemochonk", strata::nemochonk::run_paged_engine, argc, argv);
}
