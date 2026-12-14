// library_paths_test: the check that AMD's BLAS libraries can open their kernel files (Windows' path limit; see
// include/strata/base/platform/library_paths.hpp).
#include "strata/base/platform/library_paths.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

int main() {
    int bad = 0;
    const auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++bad;
        }
    };
    const fs::path folder = fs::temp_directory_path() / "strata-library-paths-test";
    fs::remove_all(folder);
    fs::create_directories(folder / "gfx1151");
    const std::string name = "TensileLibrary_lazy_gfx1151.dat.zlib";
    std::ofstream(folder / "gfx1151" / name) << "x";
    std::ofstream(folder / "short.dat") << "x";
    // the longest path: the folder, a separator, "gfx1151", a separator and the file's name
    const size_t longest = folder.native().size() + 1 + 7 + 1 + name.size();

    expect(strata::platform::check_library_folder(folder, longest).empty(), "a path of the limit's length fits");
    const std::string problem = strata::platform::check_library_folder(folder, longest - 1);
    expect(problem.find(std::to_string(longest) + " characters") != std::string::npos, "the longest path is named");
    expect(problem.find("--app-data") != std::string::npos, "the fix is named");
    expect(strata::platform::check_library_folder(folder / "missing").empty(), "a missing folder is no problem");
    expect(strata::platform::find_library_path_problem("strata-no-such-library.dll", "library").empty(),
           "a library that is not loaded is no problem");

    // Relative to its parent, not by fs::relative: that expands 8.3 names (GitHub's temp folder is under
    // C:\Users\RUNNER~1), and gives "" for a folder on another drive, on which MSVC's fs::absolute crashes
    const fs::path original_folder = fs::current_path();
    fs::current_path(folder.parent_path());
    expect(strata::platform::check_library_folder(folder.filename(), longest - 1).find(
               std::to_string(longest) + " characters") != std::string::npos,
           "relative folders are measured by their absolute paths");
    fs::current_path(original_folder);
#if defined(_WIN32)
    const fs::path unicode = folder / L"\u00e9\U0001f600";
    fs::create_directories(unicode);
    std::ofstream(unicode / "kernel.kpack") << "x";
    const size_t unicode_length = (unicode / "kernel.kpack").native().size();
    expect(strata::platform::check_library_folder(unicode, unicode_length).empty(),
           "UTF-16 code units at the limit fit");
    expect(!strata::platform::check_library_folder(unicode, unicode_length - 1).empty(),
           "UTF-16 code units beyond the limit fail");
#endif
    fs::remove_all(folder);
    if (bad)
        return 1;
    std::printf("library_paths_test: OK\n");
    return 0;
}
