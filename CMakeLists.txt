cmake_minimum_required(VERSION 3.28)
project(quantlab_native LANGUAGES CXX)

option(QUANTLAB_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer, and add the tests" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_native native/garch.cpp)
target_compile_options(_native PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -fno-math-errno)
install(TARGETS _native LIBRARY DESTINATION quantlab)

if(QUANTLAB_SANITIZERS)
  set(flags -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_compile_options(_native PRIVATE ${flags})
  target_link_options(_native PRIVATE ${flags})
  # Python itself has no sanitizer, so the runtime has to be there before anything else, with the C++ library whose
  # exceptions it watches. The interpreter never frees what it keeps until the end: that is not a leak of the kernel.
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libasan.so OUTPUT_VARIABLE asan OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so OUTPUT_VARIABLE cxx OUTPUT_STRIP_TRAILING_WHITESPACE)
  enable_testing()
  # `-s`, or the report of a sanitizer stays in the file where pytest keeps the output of a process that has died
  add_test(NAME garch COMMAND Python::Interpreter -m pytest -s -p no:cacheprovider tests/native
           WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(garch PROPERTIES ENVIRONMENT
    "LD_PRELOAD=${asan} ${cxx};ASAN_OPTIONS=detect_leaks=0;QUANTLAB_NATIVE=$<TARGET_FILE:_native>")
endif()
