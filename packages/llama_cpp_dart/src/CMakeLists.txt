cmake_minimum_required(VERSION 3.22.1)

project(llama_cpp_dart_wrapper)

# Ensure mtmd target is built by llama.cpp even if Gradle doesn't pass flags.
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "Build llama.cpp tools" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build llama.cpp common" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "Disable CURL for Android builds" FORCE)

# 1. Setup OpenCL paths BEFORE adding llama.cpp
set(OPENCL_HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/OpenCL-Headers")

if (ANDROID)
    message(STATUS "Configuring for Android (OpenCL)...")
    message(STATUS "CMAKE_ANDROID_ARCH_ABI = ${CMAKE_ANDROID_ARCH_ABI}")

    # Define the path to the prebuilt library
    set(OPENCL_LIB_PATH "${CMAKE_CURRENT_SOURCE_DIR}/opencl-libs/android/${CMAKE_ANDROID_ARCH_ABI}/libOpenCL.so")

    # Create the imported target for your wrapper to use later
    add_library(opencl-lib SHARED IMPORTED)
    set_target_properties(opencl-lib PROPERTIES IMPORTED_LOCATION "${OPENCL_LIB_PATH}")
    
    # CRITICAL: Force llama.cpp (and ggml) to use these paths instead of searching system paths
    set(OpenCL_FOUND TRUE CACHE BOOL "OpenCL found" FORCE)
    set(OpenCL_INCLUDE_DIR "${OPENCL_HEADERS_DIR}" CACHE PATH "OpenCL include dir" FORCE)
    set(OpenCL_LIBRARY "${OPENCL_LIB_PATH}" CACHE FILEPATH "OpenCL library" FORCE)
endif()

# 2. Add llama.cpp (This builds llama, ggml, and applies the -DGGML_OPENCL flags)
add_subdirectory(llama.cpp)

# 3. Wire Android libraries to llama.cpp's mtmd target
if (ANDROID)
    find_library(log-lib log)

    if (TARGET mtmd)
        target_link_libraries(mtmd PUBLIC ${log-lib})
        if (GGML_OPENCL)
            target_link_libraries(mtmd PUBLIC opencl-lib)
        endif()
    else()
        message(FATAL_ERROR "mtmd target not found. Ensure LLAMA_BUILD_COMMON and LLAMA_BUILD_TOOLS are ON.")
    endif()
endif()
