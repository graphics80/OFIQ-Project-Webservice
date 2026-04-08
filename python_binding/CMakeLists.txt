cmake_minimum_required(VERSION 3.18)
project(ofiq_pybind CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- Required external inputs (passed via -D at configure time) ----
# OFIQ_INSTALL_DIR : path to install_x86_64_linux (contains Release/lib/ and include/)
# OFIQ_SOURCE_DIR  : path to repo root (for module headers like image_io.h)

if(NOT OFIQ_INSTALL_DIR)
    message(FATAL_ERROR "OFIQ_INSTALL_DIR must be set via -DOFIQ_INSTALL_DIR=<path>")
endif()
if(NOT OFIQ_SOURCE_DIR)
    message(FATAL_ERROR "OFIQ_SOURCE_DIR must be set via -DOFIQ_SOURCE_DIR=<path>")
endif()

# Use conan-generated cmake files for finding magic_enum etc.
list(APPEND CMAKE_PREFIX_PATH "${OFIQ_SOURCE_DIR}/build/conan")
list(APPEND CMAKE_MODULE_PATH "${OFIQ_SOURCE_DIR}/build/conan")

find_package(pybind11 REQUIRED)
find_package(magic_enum REQUIRED)

# Locate the installed libofiq_lib.so
find_library(OFIQ_LIB
    NAMES ofiq_lib
    PATHS "${OFIQ_INSTALL_DIR}/Release/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

# Collect module include directories (same glob pattern as CMakeLists.ubuntu.cmake)
file(GLOB_RECURSE _ofiq_module_dirs
    LIST_DIRECTORIES true
    "${OFIQ_SOURCE_DIR}/OFIQlib/modules/[^.]*")
list(FILTER _ofiq_module_dirs EXCLUDE REGEX "/src$")

pybind11_add_module(ofiq_pybind MODULE ofiq_pybind.cpp)

target_include_directories(ofiq_pybind PRIVATE
    "${OFIQ_INSTALL_DIR}/include"
    "${OFIQ_SOURCE_DIR}/OFIQlib/include"
    "${OFIQ_SOURCE_DIR}/OFIQlib/modules/utils"
    "${OFIQ_SOURCE_DIR}/extern/thirdParty"
    ${_ofiq_module_dirs}
)

target_link_libraries(ofiq_pybind PRIVATE
    ${OFIQ_LIB}
    magic_enum::magic_enum
)

# Embed RPATH so the module finds libofiq_lib.so at /app/lib inside Docker
set_target_properties(ofiq_pybind PROPERTIES
    INSTALL_RPATH "/app/lib"
    BUILD_WITH_INSTALL_RPATH FALSE
    INSTALL_RPATH_USE_LINK_PATH FALSE
)

install(TARGETS ofiq_pybind
    LIBRARY DESTINATION lib
)
