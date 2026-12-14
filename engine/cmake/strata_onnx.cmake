# Only the opt-in text engine needs ONNX Runtime. FETCHCONTENT_SOURCE_DIR_ORT can name an unpacked SDK.
include(FetchContent)
if(WIN32)
  set(archive onnxruntime-win-x64-1.32.0.zip)
  set(digest aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127)
else()
  set(archive onnxruntime-linux-x64-1.32.0.tgz)
  set(digest bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503)
endif()
FetchContent_Declare(ort
  URL "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/${archive}"
  URL_HASH SHA256=${digest} DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(ort)

add_executable(strata-onnx src/program/onnx_main.cpp src/models/onnx/engine.cpp)
strata_utf8_manifest(strata-onnx)
target_include_directories(strata-onnx SYSTEM PRIVATE "${ort_SOURCE_DIR}/include")
find_library(ORT_LIBRARY onnxruntime PATHS "${ort_SOURCE_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
target_link_libraries(strata-onnx PRIVATE strata_serve strata_kernels_cpu "${ORT_LIBRARY}")
if(WIN32)
  add_custom_command(TARGET strata-onnx POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ort_SOURCE_DIR}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:strata-onnx>" VERBATIM)
endif()
