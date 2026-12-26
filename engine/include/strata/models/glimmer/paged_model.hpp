// include/strata/models/glimmer/paged_model.hpp - Muse Glimmer on the shared paged engine
// (include/strata/common/serve/paged_engine.hpp).
#pragma once

namespace strata::glimmer {

/// Runs the engine with the program's arguments; returns its exit status.
int run_paged_engine(int argc, char** argv);

}  // namespace strata::glimmer
