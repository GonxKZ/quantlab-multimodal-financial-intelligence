cmake_minimum_required(VERSION 3.28)
project(quantlab_native LANGUAGES CXX)

option(QUANTLAB_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer, and add the tests" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # clang-tidy reads it

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

add_library(garch STATIC native/garch.cpp)
target_include_directories(garch PUBLIC native)
target_compile_options(garch PRIVATE -fno-math-errno)
pybind11_add_module(_native native/module.cpp)
target_link_libraries(_native PRIVATE garch)
install(TARGETS _native LIBRARY DESTINATION quantlab)
set(targets garch _native)

if(QUANTLAB_SANITIZERS)
  enable_testing()
  add_executable(garch_test native/tests/garch_test.cpp)
  target_link_libraries(garch_test PRIVATE garch)
  list(APPEND targets garch_test)
  add_test(NAME garch COMMAND garch_test)

  # Python itself has no sanitizer, so the runtime has to be there before anything else, with the C++ library whose
  # exceptions it watches. The interpreter never frees what it keeps until the end: that is not a leak of the kernel.
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libasan.so OUTPUT_VARIABLE asan OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so OUTPUT_VARIABLE cxx OUTPUT_STRIP_TRAILING_WHITESPACE)
  # `-s`, or the report of a sanitizer stays in the file where pytest keeps the output of a process that has died
  add_test(NAME from_python COMMAND Python::Interpreter -m pytest -s -p no:cacheprovider tests/native
           WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(from_python PROPERTIES ENVIRONMENT
    "LD_PRELOAD=${asan} ${cxx};ASAN_OPTIONS=detect_leaks=0;QUANTLAB_NATIVE=$<TARGET_FILE:_native>")
endif()

foreach(target ${targets})
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
  if(QUANTLAB_SANITIZERS)
    set(flags -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_compile_options(${target} PRIVATE ${flags})
    target_link_options(${target} PRIVATE ${flags})
  endif()
endforeach()
