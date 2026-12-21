# bin/

This directory ships the rebuilt Galaxy Person Hub binary for zero-config auto-start:

- Windows: `bin/galaxy_person.exe` (bundled here; rebuilt from `galaxy_plugin/`, including the
  concept-map endpoints, the L4 memory-gate / overthinking-circuit endpoints, L4 tacit
  默契交互 fields (`l4.tacit` / `core.jue.tacit`) and the phone-gated external-message endpoints:
  `/api/phone`, `/api/ingress/{platform}`, phone actions)
- Standalone Web UI: `bin/web/index.html` (bundled copy of `galaxy_plugin/web/index.html`; the
  backend serves it at `http://127.0.0.1:18083/` even when the DSH bundle is installed in an
  isolated profile directory without the repo's `galaxy_plugin/` source tree).

Auto-start checks `bin/galaxy_person.exe` before the repository build directories, so a
profile-installed copy of this bundle still finds a runnable Hub. Linux/macOS builds can place
`bin/galaxy_person` beside it.

Lookup order when neither `config.binaryPath` nor `GALAXY_PERSON_BIN` is set:

1. `bin/galaxy_person.exe`, `bin/galaxy_person`
2. `../galaxy_plugin/build/galaxy_person.exe`, `../galaxy_plugin/build/Release/galaxy_person.exe`
   (and the same without `.exe`)

There is **no `PATH` search**. An explicit `binaryPath` or `GALAXY_PERSON_BIN` is the only
candidate (no fallback search). Before auto-starting, the binary is verified against a pinned
SHA-256: the bundled exe is always checked against `bin/galaxy_person.exe.sha256` (refused if
missing/mismatched); an explicit path can be pinned with `binarySha256` /
`GALAXY_PERSON_BIN_SHA256` (unpinned explicit paths are allowed but logged as a warning). The
child process receives a minimal environment (OS essentials + `GALAXY_*` only), never the full
`process.env`.
When `home` is not configured, auto-start uses `<repo>/.galaxy-person` (or
`GALAXY_PERSON_HOME` / `config.home`); it never falls back to `~/.galaxy-person` while a
workspace root is detectable.

Rebuild instructions: build `galaxy_plugin/` with CMake (the build writes
`galaxy_plugin/build/galaxy_person.exe`) and copy the new binary here. See
`galaxy_plugin/API.md` for CLI flags and endpoints.
