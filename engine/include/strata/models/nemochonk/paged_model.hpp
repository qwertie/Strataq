// include/strata/models/nemochonk/paged_model.hpp - Mistral 5 NemoChonk on the paged engine: strata-nemochonk.
#pragma once

namespace strata::nemochonk {

/// Loads the model that `argv` names (--model FILE.gguf) and serves the engine's protocol until its input ends.
/// Returns main's exit code.
int run_paged_engine(int argc, char** argv);

}  // namespace strata::nemochonk
