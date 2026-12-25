cmake_minimum_required(VERSION 3.20)
project(galaxy_person LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# --- bundled SQLite amalgamation (public domain) ---
add_library(galaxy_sqlite3 STATIC third_party/sqlite/sqlite3.c)
target_include_directories(galaxy_sqlite3 PUBLIC third_party/sqlite)
target_compile_definitions(galaxy_sqlite3 PRIVATE
  SQLITE_THREADSAFE=1
  SQLITE_OMIT_LOAD_EXTENSION=1
  SQLITE_DQS=0
  SQLITE_DEFAULT_MEMSTATUS=0
  SQLITE_USE_URI=1
  _CRT_SECURE_NO_WARNINGS
)
if(MSVC)
  target_compile_options(galaxy_sqlite3 PRIVATE /w)
else()
  target_compile_options(galaxy_sqlite3 PRIVATE -w)
endif()

# --- standalone C++ person hub ---
add_executable(galaxy_person
  src/main.cpp
  src/util.cpp
  src/config.cpp
  src/db.cpp
  src/events.cpp
  src/persona.cpp
  src/memory.cpp
  src/l4_gate.cpp
  src/world.cpp
  src/phone.cpp
  src/envtime.cpp
  src/maintenance.cpp
  src/providers.cpp
  src/prompt.cpp
  src/hub.cpp
  src/hub_chat.cpp
  src/hub_concept.cpp
  src/api.cpp
  src/selftest.cpp
)
target_include_directories(galaxy_person PRIVATE
  src
  third_party
  third_party/sqlite
)
target_compile_definitions(galaxy_person PRIVATE
  NOMINMAX
  WIN32_LEAN_AND_MEAN
  _WIN32_WINNT=0x0601
  CPPHTTPLIB_THREAD_POOL_COUNT=8
  CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=8192
)
if(MSVC)
  target_compile_options(galaxy_person PRIVATE /utf-8 /EHsc /W3 /bigobj /MP /permissive-)
  target_compile_definitions(galaxy_person PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
target_link_libraries(galaxy_person PRIVATE galaxy_sqlite3)
if(WIN32)
  target_link_libraries(galaxy_person PRIVATE winhttp ws2_32)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(galaxy_person PRIVATE Threads::Threads)
endif()

# Copy the standalone web UI beside the executable for portable runs.
add_custom_command(TARGET galaxy_person POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory
          "${CMAKE_CURRENT_SOURCE_DIR}/web"
          "$<TARGET_FILE_DIR:galaxy_person>/web"
  COMMENT "Copying web UI next to galaxy_person"
)
