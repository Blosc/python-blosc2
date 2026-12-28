cmake_minimum_required(VERSION 3.15.0)

if(WIN32)
    cmake_policy(SET CMP0091 NEW)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL" CACHE STRING "" FORCE)
endif()


if(WIN32 AND CMAKE_GENERATOR MATCHES "Visual Studio")
    if(NOT DEFINED CMAKE_GENERATOR_TOOLSET)
        set(CMAKE_GENERATOR_TOOLSET "ClangCL" CACHE STRING "Use ClangCL toolset for C99/C11 support on Windows." FORCE)
    endif()
endif()

project(python-blosc2)

# Update to the latest minimum C-Blosc2 version, and to the actual bundled one
set(BLOSC2_MIN_VERSION 4.0.0)
# Paired next-major constructor branch; C/Cython consumers rebuild together.
set(BLOSC2_BUNDLED_VERSION b4ef1e7bf45f304d44e5b817e4e3e49f69d1903b)

if(WIN32 AND NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "Windows builds require clang-cl. Set CC/CXX to clang-cl or configure CMake with -T ClangCL.")
endif()

# Specifying Python version below is tricky, but if you don't specify the minimum version here,
# it would not consider python3 when looking for the executable. This is problematic since Fedora
# does not include a python symbolic link to python3.
# find_package(Python 3.12 COMPONENTS Interpreter NumPy Development.Module REQUIRED)
# IMO, this would need to be solved in Fedora, so we can just use the following line:
find_package(Python COMPONENTS Interpreter NumPy Development.Module
             ${SKBUILD_SABI_COMPONENT} REQUIRED)

# abi3 (Stable ABI) support.  scikit-build-core sets SKBUILD_SABI_COMPONENT to
# "Development.SABIModule" and SKBUILD_SABI_VERSION to e.g. "3.11" when
# `wheel.py-api` requests a limited-API build; both are empty otherwise, so a
# plain CMake invocation keeps the version-specific behaviour.  Passing
# USE_SABI to Python_add_library defines Py_LIMITED_API for the target (which
# is what flips Cython into CYTHON_LIMITED_API mode) and, together with
# WITH_SOABI, names the module `<name>.abi3.so` instead of
# `<name>.cpython-3XY-<plat>.so`.
#
# Note scikit-build-core silently ignores py-api on free-threaded
# interpreters, so cp3XXt builds fall back to version-specific wheels on their
# own -- abi3t (PEP 803) is a separate ABI that Cython cannot emit yet.
if(SKBUILD_SABI_VERSION)
  set(B2_SABI USE_SABI ${SKBUILD_SABI_VERSION})
  message(STATUS "Building limited-API (abi3) modules for Python ${SKBUILD_SABI_VERSION}+")
else()
  set(B2_SABI "")
endif()

# Add custom command to generate the version file
add_custom_command(
  OUTPUT src/blosc2/version.py
  COMMAND ${Python_EXECUTABLE} generate_version.py
  DEPENDS generate_version.py pyproject.toml
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  VERBATIM
)

# Compile the Cython extension manually...
add_custom_command(
  OUTPUT blosc2_ext.c
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/blosc2_ext.pyx" --output-file blosc2_ext.c
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/blosc2_ext.pyx"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/blosc2_ext.pxd"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/block_reductions.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/pairwise_sum_bridge.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/dsl_array_bridge.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/dsl_artifact_bridge.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/b2nd_kernel_pilot.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/dsl_graph_bridge.h"
  VERBATIM)

add_custom_command(
  OUTPUT indexing_ext.c
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/indexing_ext.pyx" --output-file indexing_ext.c
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/indexing_ext.pyx"
  VERBATIM)

add_custom_command(
  OUTPUT groupby_ext.c
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/groupby_ext.pyx" --output-file groupby_ext.c
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/groupby_ext.pyx"
  VERBATIM)

add_custom_command(
  OUTPUT utf8_ext.c
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/utf8_ext.pyx" --output-file utf8_ext.c
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/utf8_ext.pyx"
  VERBATIM)

add_custom_command(
  OUTPUT stores_ext.c
  COMMAND Python::Interpreter -m cython
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/stores_ext.pyx" --output-file stores_ext.c
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/stores_ext.pyx"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/stores_ext.pxd"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2/blosc2_ext.pxd"
  VERBATIM)

# ...and add it to the target
Python_add_library(blosc2_ext MODULE ${B2_SABI} WITH_SOABI blosc2_ext.c)
target_sources(blosc2_ext PRIVATE src/blosc2/matmul_kernels.c)
target_include_directories(blosc2_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2)
if(UNIX)
  target_link_libraries(blosc2_ext PRIVATE ${CMAKE_DL_LIBS})
endif()
Python_add_library(indexing_ext MODULE ${B2_SABI} WITH_SOABI indexing_ext.c)
Python_add_library(groupby_ext MODULE ${B2_SABI} WITH_SOABI groupby_ext.c)
Python_add_library(utf8_ext MODULE ${B2_SABI} WITH_SOABI utf8_ext.c)
# NpyString_pack() and friends are part of NumPy's 2.0 C API; opt in
# explicitly since numpy/*.h otherwise targets an older API version by
# default for source compatibility.
target_compile_definitions(utf8_ext PRIVATE NPY_TARGET_VERSION=NPY_2_0_API_VERSION)
Python_add_library(stores_ext MODULE ${B2_SABI} WITH_SOABI stores_ext.c)

# We need to link against NumPy
target_link_libraries(blosc2_ext PRIVATE Python::NumPy)
target_link_libraries(indexing_ext PRIVATE Python::NumPy)
target_link_libraries(groupby_ext PRIVATE Python::NumPy)
target_link_libraries(utf8_ext PRIVATE Python::NumPy)
target_link_libraries(stores_ext PRIVATE Python::NumPy)
target_include_directories(stores_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/blosc2
    $<TARGET_PROPERTY:miniexpr_static,INTERFACE_INCLUDE_DIRECTORIES>
)

# Fetch and build miniexpr library
include(FetchContent)

option(B2_EXPERIMENTAL_SHARED_MINIEXPR_CORE
  "Use a single miniexpr core target in the bundled native C-Blosc2 build" OFF)
if(B2_EXPERIMENTAL_SHARED_MINIEXPR_CORE)
  if(USE_SYSTEM_BLOSC2 OR DEFINED ENV{USE_SYSTEM_BLOSC2} OR EMSCRIPTEN)
    message(FATAL_ERROR "B2_EXPERIMENTAL_SHARED_MINIEXPR_CORE requires a native bundled C-Blosc2 build")
  endif()
  if(BLOSC2_MINIEXPR_ROOT)
    message(FATAL_ERROR "B2_EXPERIMENTAL_SHARED_MINIEXPR_CORE cannot use a separate BLOSC2_MINIEXPR_ROOT")
  endif()
  set(BLOSC2_USE_PARENT_MINIEXPR ON)
  set(MINIEXPR_INSTALL_CORE ON)
  set(BLOSC2_BUNDLED_VERSION 01afc5cad630df325903256651061c78a3fc9a36)
  set(B2_MINIEXPR_REVISION a28332f788a6fce7e794e3603de2df187573f989)
else()
  set(B2_MINIEXPR_REVISION 9eb13499adae6abd2c4655f8d0a6c3690ff3f88c)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(MINIEXPR_BUILD_SHARED OFF CACHE BOOL "Build miniexpr shared library" FORCE)
set(MINIEXPR_BUILD_TESTS OFF CACHE BOOL "Build miniexpr tests" FORCE)
set(MINIEXPR_BUILD_EXAMPLES OFF CACHE BOOL "Build miniexpr examples" FORCE)
set(MINIEXPR_BUILD_BENCH OFF CACHE BOOL "Build miniexpr benchmarks" FORCE)
# Standard Python builds always retain the v1 reader and native schedulers.
# Standalone miniexpr remains independently buildable without JSON.
set(MINIEXPR_BUILD_ARTIFACT ON CACHE BOOL "Build Menudet compatibility and scheduler adapter" FORCE)
# Keep miniexpr's and C-Blosc2's bundled files inside the blosc2 package.
# Without this, their install rules use the default CMAKE_INSTALL_LIBDIR
# ("lib"), which scikit-build places at site-packages/lib.
#
# These must stay RELATIVE to CMAKE_INSTALL_PREFIX (scikit-build-core points it
# at the wheel's platlib).  Both blosc2.pc.in and the exported Blosc2Targets
# compose ${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}, so an absolute value
# here produces a doubled path that no consumer can use.
set(CMAKE_INSTALL_INCLUDEDIR blosc2/include)
set(CMAKE_INSTALL_LIBDIR blosc2/lib)
set(CMAKE_INSTALL_DATADIR blosc2/share)

if(EMSCRIPTEN)
  set(MINIEXPR_ENABLE_TCC_JIT ON CACHE BOOL "Enable TCC JIT in Emscripten builds" FORCE)
  set(MINIEXPR_WASM32_SIDE_MODULE ON CACHE BOOL "Use host-registered wasm32 JIT helpers" FORCE)
elseif(WIN32 AND (CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64"
                  OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|AARCH64|arm64|aarch64)$"))
  # Keep Windows/ARM64 on interpreter mode until minicc/libtcc supports this target.
  set(MINIEXPR_ENABLE_TCC_JIT OFF CACHE BOOL "TinyCC lacks a Windows ARM64 backend" FORCE)
endif()

FetchContent_Declare(miniexpr
    GIT_REPOSITORY https://codeberg.org/Blosc/miniexpr.git
    GIT_TAG ${B2_MINIEXPR_REVISION}
    # SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../miniexpr
)
FetchContent_MakeAvailable(miniexpr)

# Reject an old source override instead of mixing beta Python bindings with a
# different native ABI.
file(STRINGS "${miniexpr_SOURCE_DIR}/src/miniexpr.h" B2_MENUDET_VERSION
  REGEX "^#define ME_MENUDET_DSL_VERSION \"0\\.1\"")
if(NOT B2_MENUDET_VERSION)
  message(FATAL_ERROR "Python-Blosc2 requires Menudet 0.1 beta native sources. Update FETCHCONTENT_SOURCE_DIR_MINIEXPR or use the bundled pin.")
endif()
file(STRINGS "${miniexpr_SOURCE_DIR}/src/miniexpr_artifact.h" B2_CORE_PREPARE_API
  REGEX "^#define ME_ARTIFACT_DIRECT_PREPARE_VERSION 1")
if(NOT B2_CORE_PREPARE_API)
  message(FATAL_ERROR "Python-Blosc2 5.0 requires the miniexpr 1.0 direct preparation API. Update FETCHCONTENT_SOURCE_DIR_MINIEXPR or use the bundled pin.")
endif()
if(B2_EXPERIMENTAL_SHARED_MINIEXPR_CORE)
  file(STRINGS "${miniexpr_SOURCE_DIR}/src/miniexpr_artifact.h" B2_CORE_BORROW_API
    REGEX "^#define ME_ARTIFACT_BORROW_CORE_VERSION 1")
  if(NOT B2_CORE_BORROW_API)
    message(FATAL_ERROR "The C-Blosc2 scheduler pilot requires miniexpr's prepared-core borrow API")
  endif()
endif()
file(STRINGS "${miniexpr_SOURCE_DIR}/src/miniexpr_kernel.h" B2_CORE_API_VERSION
  REGEX "^#define ME_KERNEL_API_VERSION 1")
if(NOT B2_CORE_API_VERSION)
  message(FATAL_ERROR "Python-Blosc2 5.0 requires the qualified miniexpr 1.0 core contract. Update FETCHCONTENT_SOURCE_DIR_MINIEXPR or use the bundled pin.")
endif()

# The adapter links the core transitively; avoid duplicate static archives.
if(TARGET miniexpr_artifact)
  target_link_libraries(blosc2_ext PRIVATE miniexpr_artifact)
  target_compile_definitions(blosc2_ext PRIVATE B2_HAVE_MENUDET_ARTIFACT=1)
  file(STRINGS "${miniexpr_SOURCE_DIR}/src/miniexpr_artifact.h" B2_ARRAY_SOURCE_DECLARATION
    REGEX "^me_artifact_status me_artifact_eval_array_sources\\(")
  if(B2_ARRAY_SOURCE_DECLARATION)
    target_compile_definitions(blosc2_ext PRIVATE B2_HAVE_ARRAY_SOURCES=1)
  endif()
  if(EXISTS "${miniexpr_SOURCE_DIR}/src/miniexpr_graph.h")
    target_compile_definitions(blosc2_ext PRIVATE B2_HAVE_NATIVE_GRAPH=1)
    file(STRINGS "${miniexpr_SOURCE_DIR}/src/miniexpr_graph.h" B2_GRAPH_SOURCE_DECLARATION
      REGEX "^me_graph_status me_graph_execute_sources\\(")
    if(B2_GRAPH_SOURCE_DECLARATION AND B2_ARRAY_SOURCE_DECLARATION)
      target_compile_definitions(blosc2_ext PRIVATE B2_HAVE_GRAPH_SOURCES=1)
    endif()
  endif()
  FetchContent_GetProperties(yyjson SOURCE_DIR B2_YYJSON_SOURCE_DIR)
  install(FILES "${B2_YYJSON_SOURCE_DIR}/LICENSE"
    DESTINATION ${SKBUILD_METADATA_DIR}/licenses/miniexpr RENAME LICENSE-YYJSON)
endif()
if(APPLE)
  target_link_libraries(blosc2_ext PRIVATE "-framework Accelerate")
endif()

target_compile_features(blosc2_ext PRIVATE c_std_11)
target_compile_features(indexing_ext PRIVATE c_std_11)
target_compile_features(groupby_ext PRIVATE c_std_11)
target_compile_features(utf8_ext PRIVATE c_std_11)
if(WIN32 AND CMAKE_C_COMPILER_ID STREQUAL "Clang")
    execute_process(
        COMMAND "${CMAKE_C_COMPILER}" -print-resource-dir
        OUTPUT_VARIABLE _clang_resource_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_clang_resource_dir)
        set(_clang_builtins_names)
        if(CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64"
           OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|AARCH64|arm64|aarch64)$")
            list(APPEND _clang_builtins_names
                clang_rt.builtins-aarch64
                clang_rt.builtins-arm64)
        elseif(CMAKE_VS_PLATFORM_NAME STREQUAL "x64"
               OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|X86_64|amd64|x86_64)$")
            list(APPEND _clang_builtins_names clang_rt.builtins-x86_64)
        elseif(CMAKE_VS_PLATFORM_NAME STREQUAL "Win32"
               OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(X86|x86|i[3-6]86)$")
            list(APPEND _clang_builtins_names clang_rt.builtins-i386)
        endif()
        foreach(_clang_builtins_name IN LISTS _clang_builtins_names)
            set(_clang_builtins "${_clang_resource_dir}/lib/windows/${_clang_builtins_name}.lib")
            if(EXISTS "${_clang_builtins}")
                target_link_libraries(blosc2_ext PRIVATE "${_clang_builtins}")
                break()
            endif()
        endforeach()
        unset(_clang_builtins)
        unset(_clang_builtins_name)
        unset(_clang_builtins_names)
    endif()
    unset(_clang_resource_dir)
endif()

if(DEFINED ENV{USE_SYSTEM_BLOSC2})
    set(USE_SYSTEM_BLOSC2 ON)
endif()

if(USE_SYSTEM_BLOSC2)
    set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(Blosc2 REQUIRED IMPORTED_TARGET blosc2>=${BLOSC2_MIN_VERSION})
    # Selected pkg-config headers must precede unrelated /usr/local headers.
    set_property(TARGET blosc2_ext PROPERTY NO_SYSTEM_FROM_IMPORTED TRUE)
    target_link_libraries(blosc2_ext PRIVATE PkgConfig::Blosc2)
    target_link_libraries(stores_ext PRIVATE PkgConfig::Blosc2)
else()
    if(EMSCRIPTEN)
        # Browser/Pyodide environments do not compile or link C consumers
        # against C-Blosc2; avoid shipping duplicate static/shared libraries
        # and headers inside the wasm32 wheel.
        set(STATIC_LIB ON CACHE BOOL "Build a static version of the blosc library.")
        set(SHARED_LIB OFF CACHE BOOL "Build a shared library version of the blosc library.")
        set(BUILD_STATIC ON CACHE BOOL "Build a static version of the blosc library." FORCE)
        set(BUILD_SHARED OFF CACHE BOOL "Build a shared library version of the blosc library." FORCE)
        set(BLOSC_INSTALL OFF)
    else()
        set(STATIC_LIB ON CACHE BOOL "Build a static version of the blosc library.")
        set(SHARED_LIB ON CACHE BOOL "Build a shared library version of the blosc library.")
        # we will put the binaries of the C-Blosc2 library into the wheels according to PEP
        set(BLOSC_INSTALL ON)
    endif()
    set(BUILD_TESTS OFF CACHE BOOL "Build C-Blosc2 tests")
    set(BUILD_EXAMPLES OFF CACHE BOOL "Build C-Blosc2 examples")
    set(BUILD_BENCHMARKS OFF CACHE BOOL "Build C-Blosc2 benchmarks")
    set(BUILD_FUZZERS OFF CACHE BOOL "Build C-Blosc2 fuzzers")
    if(WIN32 AND (CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64"
        OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|AARCH64|arm64|aarch64)$"))
        # Build failure fixed in https://github.com/zlib-ng/zlib-ng/pull/2274
        # This can be removed when we update to the next zlib-ng release.
        set(WITH_ZLIB_OPTIM OFF CACHE BOOL "zlib-ng ARM paths need zlib-ng#2274" FORCE)
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(Blosc2_INSTALL_CMAKEDIR ${CMAKE_INSTALL_LIBDIR}/cmake/blosc2) # directory for cmake files
    set(CMAKE_INSTALL_BINDIR blosc2/lib) # directory for libblosc2.dll on windows
    include(FetchContent)
    FetchContent_Declare(blosc2
        GIT_REPOSITORY https://codeberg.org/Blosc/c-blosc2.git
        GIT_TAG ${BLOSC2_BUNDLED_VERSION}
        # SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../c-blosc2
    )
    FetchContent_MakeAvailable(blosc2)
    if(B2_EXPERIMENTAL_SHARED_MINIEXPR_CORE)
        target_include_directories(blosc2_ext PRIVATE "${blosc2_SOURCE_DIR}/blosc")
        target_compile_definitions(blosc2_ext PRIVATE B2_HAVE_B2ND_KERNEL_PILOT)
    endif()
    file(STRINGS "${blosc2_SOURCE_DIR}/include/blosc2.h" _blosc2_version_line
         REGEX "^#define[ \t]+BLOSC2_VERSION_STRING")
    string(REGEX REPLACE ".*\"([^\"]+)\".*" "\\1" BLOSC2_PC_VERSION "${_blosc2_version_line}")
    if(BLOSC2_PC_VERSION VERSION_LESS BLOSC2_MIN_VERSION)
        message(FATAL_ERROR
            "Python-Blosc2 requires C-Blosc2 >= ${BLOSC2_MIN_VERSION}; "
            "the selected source reports ${BLOSC2_PC_VERSION}.")
    endif()
    include_directories("${blosc2_SOURCE_DIR}/include")
    if(EMSCRIPTEN)
        # Pyodide loads extension modules directly and cannot resolve a
        # sibling libblosc2.so, so link C-Blosc2 statically into each module.
        target_link_libraries(blosc2_ext PRIVATE blosc2_static)
        target_link_libraries(stores_ext PRIVATE blosc2_static)
    else()
        # Both extensions exchange SChunks and must share C-Blosc2's initialized
        # codec/I/O registries rather than carry independent static copies.
        target_link_libraries(blosc2_ext PRIVATE blosc2_shared)
        target_link_libraries(stores_ext PRIVATE blosc2_shared)
    endif()

    # scikit-build-core's wheel writer follows symlinks, so each of the three
    # names C-Blosc2 installs for the shared library (the VERSION real file
    # plus the SOVERSION and bare symlinks) lands in the wheel as a full copy.
    # Teaching the writer to preserve them would not help either: pip
    # materialises a symlink stored in a wheel as a regular file holding the
    # link target as text.
    #
    # Nothing references the fully versioned name -- it is only a symlink
    # target -- so drop VERSION and keep the two that are used:
    # libblosc2.<SOVERSION>, the SONAME a linked application loads, and the
    # bare name that -lblosc2 resolves.  Two copies instead of three.
    if(NOT EMSCRIPTEN)
        if(TARGET blosc2_shared)
            set_property(TARGET blosc2_shared PROPERTY VERSION)
        endif()

        # Overwrite the blosc2.pc that C-Blosc2 just installed with a relocatable
        # one; see cmake/blosc2-relocatable.pc.in.  Two things make this work:
        #  - it is declared after FetchContent_MakeAvailable(), so it runs after
        #    C-Blosc2's own install rule;
        #  - it uses install(CODE) rather than install(FILES), because the latter
        #    goes through file(INSTALL), which skips the copy when source and
        #    destination share a timestamp -- and both .pc files are generated
        #    within the same second, so the upstream one would silently survive.
        # The version is read from the bundled header rather than from
        # BLOSC2_BUNDLED_VERSION, which may be pinned to a bare commit hash.
        install(CODE "
            set(BLOSC2_PC_VERSION \"${BLOSC2_PC_VERSION}\")
            configure_file(
                \"${PROJECT_SOURCE_DIR}/cmake/blosc2-relocatable.pc.in\"
                \"\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/pkgconfig/blosc2.pc\"
                @ONLY)
        ")
    endif()
endif()

if(UNIX AND NOT EMSCRIPTEN)
  set_target_properties(blosc2_ext stores_ext PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$<IF:$<PLATFORM_ID:Darwin>,@loader_path/lib,\$ORIGIN/lib>"
  )
endif()

if(WIN32)
  if(TARGET blosc2_shared)
    add_custom_command(TARGET blosc2_ext POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_FILE:blosc2_shared>
              $<TARGET_FILE_DIR:blosc2_ext>
    )
  endif()
endif()

# Python extension -> site-packages/blosc2
install(
  TARGETS blosc2_ext indexing_ext groupby_ext utf8_ext stores_ext
  LIBRARY DESTINATION ${SKBUILD_PLATLIB_DIR}/blosc2
)

install(
  FILES "${miniexpr_SOURCE_DIR}/src/me_jit_glue.js"
  DESTINATION ${SKBUILD_PLATLIB_DIR}/blosc2
)

# The wheel bundles miniexpr's libtcc (LGPL 2.1), so its license texts have to
# travel with it.  miniexpr's own install rules put them under blosc2/share,
# which keeps them next to the library for C consumers; mirror them into
# .dist-info/licenses as well, which is where PEP 639 tooling looks.
install(
  FILES
    "${miniexpr_SOURCE_DIR}/LICENSE"
    "${miniexpr_SOURCE_DIR}/LICENSE-LIBTCC"
    "${miniexpr_SOURCE_DIR}/LICENSE-SLEEF"
    "${miniexpr_SOURCE_DIR}/LICENSE-TINYEXPR"
    "${miniexpr_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
  DESTINATION ${SKBUILD_METADATA_DIR}/licenses/miniexpr
)
