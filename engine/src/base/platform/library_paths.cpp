// AMD's BLAS libraries and Windows' path limit: see include/strata/base/platform/library_paths.hpp
#include "strata/base/platform/library_paths.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::platform {

std::string find_library_path_problem(const char* dll, const char* subfolder) {
#if defined(_WIN32)
    static std::mutex lock;
    static std::map<std::string, std::string> answers;
    std::lock_guard<std::mutex> hold(lock);
    const std::string key = std::string(dll) + '\n' + subfolder;
    if (const auto found = answers.find(key); found != answers.end())
        return found->second;
    std::string& answer = answers[key];
    if (HMODULE module = GetModuleHandleA(dll)) {
        std::wstring file(32768, L'\0');
        file.resize(GetModuleFileNameW(module, file.data(), (DWORD) file.size()));
        if (!file.empty())
            answer = check_library_folder(std::filesystem::path(file).parent_path() / subfolder);
    }
    return answer;
#else
    (void) dll;
    (void) subfolder;
    return "";
#endif
}

void exit_if_library_path_problem(const char* dll, const char* subfolder) {
    const std::string problem = find_library_path_problem(dll, subfolder);
    if (problem.empty())
        return;
    std::fprintf(stderr, "error: %s.\n", problem.c_str());
    std::fflush(stderr);
    // Without the destructors of statics, which other threads (the HIP runtime's) may still use: std::exit ended
    // the engine with 0xC0000409 instead of 1
    std::_Exit(1);
}

std::string check_library_folder(const std::filesystem::path& folder, size_t limit) {
    // Listed through a \\?\ path on Windows, which has no length limit, so that the too-long paths are found too
    const std::filesystem::path base = std::filesystem::absolute(folder).lexically_normal();
    std::filesystem::path listed = base;
#if defined(_WIN32)
    if (base.is_absolute() && base.native().rfind(LR"(\\?\)", 0) != 0)
        listed = base.native().rfind(LR"(\\)", 0) == 0
            ? LR"(\\?\UNC\)" + base.native().substr(2) : LR"(\\?\)" + base.native();
#endif
    const size_t folder_length = base.native().size(), listed_length = listed.native().size();
    size_t longest = 0;
    std::error_code error;
    for (auto it = std::filesystem::recursive_directory_iterator(listed, error);
         !error && it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
        if (it->is_regular_file(error))
            longest = std::max(longest, folder_length + it->path().native().size() - listed_length);
    }
    if (longest <= limit)
        return "";
    const std::u8string name = folder.u8string();
    return "AMD's libraries in " + std::string(name.begin(), name.end()) +
           " cannot open their files: the longest path there has " +
           std::to_string(longest) + " characters, and Windows allows " + std::to_string(limit) +
           ". Choose a shorter folder for Strataq's data (--app-data), or move the libraries to a shorter path";
}

}  // namespace strata::platform
