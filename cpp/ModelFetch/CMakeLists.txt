cmake_minimum_required(VERSION 3.24)
project(ModelFetch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Static runtime: this exe ships next to the plugins and must start on a machine without the VC++ redistributable.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

if(MSVC)
	add_compile_options(/W3)
endif()

add_executable(modelfetch src/main.cpp)
target_compile_definitions(modelfetch PRIVATE UNICODE _UNICODE)

# Copied into <repo>/plugins/ next to the DLLs (the toxes look for it there and in the installed folder).
set(PLUGIN_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../plugins")
add_custom_command(TARGET modelfetch POST_BUILD
	COMMAND ${CMAKE_COMMAND} -E make_directory "${PLUGIN_OUT_DIR}"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:modelfetch>" "${PLUGIN_OUT_DIR}/modelfetch.exe"
	COMMENT "Copying modelfetch.exe to plugins/")
