// include/strata/core/gpu_defaults.hpp - the settings measured to be faster on the GPUs that an engine runs on.
#pragma once

#include <string>

namespace strata::core {

struct VisibleGpus {
    std::string arch;              ///< the first one's gcnArchName (HIP builds; empty: unknown)
    bool all_integrated = false;   ///< (HIP builds) each is integrated and of that architecture
};

/// Sets the defaults of the visible GPUs (arch_defaults.hpp, nv_defaults.hpp), leaving what the user set.  Call it
/// once, before any engine code reads its settings: they are read at first use.
VisibleGpus apply_gpu_defaults();

}  // namespace strata::core
