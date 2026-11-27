# torch-dope 的 C++20 扩展 torch_dope._C 与它的 C++ 测试：顶层配置。
#
# 骨架照 PyTorch 官方的树外设备参考实现 OpenReg（pytorch@cf30153:test/cpp_extensions/open_registration_extension/
# torch_openreg/CMakeLists.txt，BSD-3-Clause，版权声明与许可文本见仓根的 THIRD_PARTY_NOTICES），按 dope 重写：
# torch 的位置由构建驱动经 PYTORCH_INSTALL_DIR 给（tools/cmake_build.py；torch 的头与库取自 torch 轮子，
# 不另装 libtorch），Python 的头目录经 PYTHON_INCLUDE_DIRS 给。
cmake_minimum_required(VERSION 3.27 FATAL_ERROR)

# 构建的钉都在这一份里：torch 版本、C++ 标准、CMake 与编译器的下限、构建矩阵。
include(${CMAKE_CURRENT_LIST_DIR}/cmake/pins.cmake)

project(torch_dope LANGUAGES CXX)

option(DOPE_BUILD_EXT "编 Python 扩展 torch_dope._C" ON)
option(DOPE_BUILD_TESTS "编 C++ 测试（挂 CTest）" OFF)
set(DOPE_SANITIZE "" CACHE STRING "只给 C++ 测试用：address 或 thread；空表示不插桩")

# ---- 编译器与 C++ 标准 ----

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(dope_compiler_minimum "${DOPE_GCC_MINIMUM}")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  set(dope_compiler_minimum "${DOPE_APPLECLANG_MINIMUM}")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set(dope_compiler_minimum "${DOPE_CLANG_MINIMUM}")
else()
  message(FATAL_ERROR
    "不认识的 C++ 编译器 ${CMAKE_CXX_COMPILER_ID}：只支持 GCC、Clang、AppleClang（下限见 cmake/pins.cmake）")
endif()
if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS dope_compiler_minimum)
  message(FATAL_ERROR
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} 低于下限 ${dope_compiler_minimum}（cmake/pins.cmake）：torch 2.13 的头按 C++20 写")
endif()

set(CMAKE_CXX_STANDARD ${DOPE_CXX_STANDARD})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# 只导出 PyInit__C 一个符号：torch 的 ASan 构建会把 _C.so 及其依赖的全局符号暴露给整个进程，重名的符号会被拦截
# （OpenReg 的 Module.cpp 里有同一条说明），所以其余一律隐藏。
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- 核心的 C 接口（设备层在核心仓）：头文件与（只给 C++ 测试链的）静态库，由构建驱动经环境变量找来 ----

set(DOPE_CORE_INCLUDE_DIR "" CACHE PATH "含 dopeadapter/eager_capi.h 的目录（核心仓的 include/）")
set(DOPE_CORE_CAPI_LIB "" CACHE FILEPATH "核心的 C 接口静态库 libdopeadapter_eager_capi.a，只给 C++ 测试链")
if(NOT EXISTS "${DOPE_CORE_INCLUDE_DIR}/dopeadapter/eager_capi.h")
  message(FATAL_ERROR
    "要 -DDOPE_CORE_INCLUDE_DIR=<含 dopeadapter/eager_capi.h 的目录>：用 tools/cmake_build.py 构建，它读环境变量 DOPE_CORE_INCLUDE")
endif()

# ---- torch：精确钉 ----

if(NOT PYTORCH_INSTALL_DIR)
  message(FATAL_ERROR "要 -DPYTORCH_INSTALL_DIR=<torch 轮子的安装目录>：用 tools/cmake_build.py 构建，它会给")
endif()
# find_package 找到过一次会把 Torch_DIR 记进缓存：换了环境里的 torch 之后会悄悄用旧的，所以每次先清。
unset(Torch_DIR CACHE)
find_package(Torch ${DOPE_TORCH_VERSION} EXACT REQUIRED CONFIG NO_DEFAULT_PATH
             PATHS "${PYTORCH_INSTALL_DIR}/share/cmake/Torch")

string(REPLACE "." ";" dope_torch_parts "${DOPE_TORCH_VERSION}")
list(GET dope_torch_parts 0 DOPE_TORCH_MAJOR)
list(GET dope_torch_parts 1 DOPE_TORCH_MINOR)
list(GET dope_torch_parts 2 DOPE_TORCH_PATCH)

# Linux：用 torch 轮子自己的 libstdc++ ABI（torch._C._GLIBCXX_USE_CXX11_ABI），由构建驱动给；对不上会在链接或运行时才炸。
if(DEFINED DOPE_TORCH_CXX11_ABI)
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${DOPE_TORCH_CXX11_ABI})
endif()

# 我方的代码不许有告警：torch 的头是系统头（导入目标的头目录），不在此列。
add_compile_options(-Wall -Wextra -Werror)

# ---- 插桩（只给 C++ 测试）----

if(DOPE_SANITIZE)
  if(NOT DOPE_SANITIZE MATCHES "^(address|thread)$")
    message(FATAL_ERROR "DOPE_SANITIZE 只认 address 或 thread，给的是 ${DOPE_SANITIZE}")
  endif()
  if(DOPE_BUILD_EXT)
    message(FATAL_ERROR
      "带 ${DOPE_SANITIZE} 插桩的 _C 加载进没插桩的 Python 要预加载运行时库，不支持：插桩只给 C++ 测试（-DDOPE_BUILD_EXT=OFF）")
  endif()
  add_compile_options(-fsanitize=${DOPE_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${DOPE_SANITIZE})
endif()

# ---- 目标 ----

add_subdirectory(csrc/runtime)
if(DOPE_BUILD_EXT)
  add_subdirectory(csrc/python)
endif()
if(DOPE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
