#pragma once

#include "util.hpp"

#include <mutex>
#include <optional>
#include <sqlite3.h>
#include <string>
#include <vector>

namespace galaxy {

class Database {
public:
    explicit Database(const std::string& path);
    ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    void exec(const std::string& sql, const json& params = json::array());
    void exec_script(const std::string& sql);
    std::vector<json> query(const std::string& sql, const json& params = json::array());
    std::optional<json> one(const std::string& sql, const json& params = json::array());
    int64_t scalar_int(const std::string& sql, const json& params = json::array());
    std::string scalar_text(const std::string& sql, const json& params = json::array());

    template <typename F>
    auto transaction(F&& f) -> decltype(f()) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        char* err = nullptr;
        if (sqlite3_exec(db_, "BEGIN IMMEDIATE", nullptr, nullptr, &err) != SQLITE_OK) {
            std::string msg = err ? err : "begin failed";
            if (err) sqlite3_free(err);
            throw std::runtime_error("sqlite begin: " + msg);
        }
        try {
            decltype(f()) result = f();
            sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr);
            return result;
        } catch (...) {
            sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
            throw;
        }
    }

    sqlite3* raw() { return db_; }
    const std::string& path() const { return path_; }

private:
    sqlite3* db_ = nullptr;
    std::string path_;
    std::recursive_mutex mu_;
    void bind(sqlite3_stmt* stmt, const json& params);
};

}  // namespace galaxy
