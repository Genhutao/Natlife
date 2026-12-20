# Vendored third-party dependencies

These files are vendored so `galaxy_plugin` builds offline without a package manager.

| File | Project | Version | License | Source |
|---|---|---|---|---|
| `httplib.h` | [cpp-httplib](https://github.com/yhirose/cpp-httplib) | v0.18.6 | MIT | `https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.18.6/httplib.h` |
| `nlohmann/json.hpp` | [nlohmann/json](https://github.com/nlohmann/json) | v3.11.3 | MIT | `https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp` |
| `sqlite/sqlite3.c`, `sqlite/sqlite3.h` | [SQLite](https://www.sqlite.org/) | 3.49.1 amalgamation | Public Domain | `https://www.sqlite.org/2025/sqlite-amalgamation-3490100.zip` |

- cpp-httplib and nlohmann/json retain their MIT license notices in the file headers.
- SQLite is in the public domain (<https://www.sqlite.org/copyright.html>).
- No modifications were made to the vendored files.
- `sqlite3.c` is compiled as a separate static library (`galaxy_sqlite3`) with warnings suppressed; see `../CMakeLists.txt`.
