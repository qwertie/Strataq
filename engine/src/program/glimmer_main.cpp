// src/program/glimmer_main.cpp - strata-glimmer: Muse Glimmer on the paged engine
// (include/strata/models/glimmer/paged_model.hpp).
#include "strata/common/serve/paged_engine.hpp"
#include "strata/models/glimmer/paged_model.hpp"

int main(int argc, char** argv) {
    return strata::serve::run_paged_main("strata-glimmer", strata::glimmer::run_paged_engine, argc, argv);
}
