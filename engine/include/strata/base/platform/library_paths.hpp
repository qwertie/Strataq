// strata/base/platform/library_paths.hpp - AMD's BLAS libraries and Windows' path limit.  hipBLASLt and rocBLAS read
// their kernel files (`hipblaslt\library\<chip>`, `rocblas\library` beside their DLLs) by plain Windows paths, which
// may not be longer than MAX_PATH.  ROCm 10.2.0's crash with an access violation instead of failing when one is
// longer: on a Strix Halo, hipBLASLt's lookup of a tuning table's solution crashed with a 260-character path to the
// kernel file it loads and worked with 259.  The app keeps its downloaded libraries in a short folder and starts the
// programs with the folder's short (8.3) name when the long one is too deep (app/src/downloads/gpu-libraries.ts);
// this check is for what is left: a volume without short names, or a program started by hand.
#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace strata::platform {

/// The most characters a kernel file's path may have for AMD's libraries to open it: MAX_PATH less its end mark.
/// app/src/downloads/gpu-libraries.ts keeps to the same limit.
inline constexpr size_t kMaxLibraryPath = 259;

/// Checks the AMD library `dll` that this process loaded (`libhipblaslt.dll`): "" when the path of every file in
/// `subfolder` beside it (`hipblaslt\library`) fits in kMaxLibraryPath characters, else a sentence for its user that
/// names the folder, the longest path and what to do.  Also "" on Linux, and when `dll` is not loaded or has no
/// such folder.  The first answer for each `dll` is kept, so a caller may ask before each use.
std::string find_library_path_problem(const char* dll, const char* subfolder);

/// Exits the program with find_library_path_problem's sentence when it has one: for rocBLAS, which nothing replaces,
/// a plain error in the log instead of a crash at its first use.
void exit_if_library_path_problem(const char* dll, const char* subfolder);

/// The rule of find_library_path_problem for folder `folder`, with limit `limit`: "" when the path of every file in it
/// and below it has at most `limit` characters (UTF-16 code units, as Windows counts them).
std::string check_library_folder(const std::filesystem::path& folder, size_t limit = kMaxLibraryPath);

}  // namespace strata::platform
