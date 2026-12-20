#include "api.hpp"
#include "config.hpp"
#include "util.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

void print_help() {
    std::cout << "Galaxy Person Hub (C++) — standalone person/prompt/state/action hub\n\n"
              << "Usage: galaxy_person [options]\n"
              << "  --home DIR       data home (default: ~/.galaxy-person or GALAXY_PLUGIN_HOME)\n"
              << "  --host HOST      bind host (default: 127.0.0.1)\n"
              << "  --port PORT      bind port (default: 18083)\n"
              << "  --print-config   print public config as JSON and exit\n"
              << "  --selftest       run built-in C++ regression tests and exit\n"
              << "  --version        print version\n"
              << "  --help           show this help\n\n"
              << "Environment: GALAXY_UPSTREAM_API_KEY, GALAXY_UPSTREAM_BASE_URL, GALAXY_UPSTREAM_MODEL,\n"
              << "  GALAXY_LOCAL_ENABLED, GALAXY_LOCAL_BASE_URL, GALAXY_LOCAL_MODEL, GALAXY_MAIN_PROVIDER,\n"
              << "  GALAXY_PLUGIN_API_KEY, GALAXY_MOCK_SCRIPT, GALAXY_PLUGIN_WEB_DIR, GALAXY_LOG_REQUESTS\n";
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::string home, host;
    int port = 0;
    bool selftest = false, print_config = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_help();
            return 0;
        }
        if (a == "--version" || a == "-v") {
            std::cout << "galaxy-person 1.0.0 (C++20)\n";
            return 0;
        }
        if (a == "--selftest") {
            selftest = true;
            continue;
        }
        if (a == "--print-config") {
            print_config = true;
            continue;
        }
        if (a == "--home" && i + 1 < argc) {
            home = argv[++i];
            continue;
        }
        if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
            continue;
        }
        if (a == "--port" && i + 1 < argc) {
            try {
                port = std::stoi(argv[++i]);
            } catch (...) {
                std::cerr << "invalid --port\n";
                return 2;
            }
            continue;
        }
        std::cerr << "unknown argument: " << a << "\nUse --help.\n";
        return 2;
    }
    if (selftest) {
        return galaxy::run_selftest();
    }
    galaxy::Config cfg = galaxy::Config::load(home, host, port);
    if (print_config) {
        std::cout << galaxy::jdump(cfg.to_public()) << std::endl;
        return 0;
    }
    try {
        return galaxy::run_server(cfg);
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << std::endl;
        return 1;
    }
}
