#pragma once

#include "util.hpp"

#include <mutex>
#include <optional>
#include <sqlite3.h>
#include <string>
#include <type_traits>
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

    // Reentrant transactions: the outermost call uses BEGIN IMMEDIATE / COMMIT /
    // ROLLBACK; nested calls use SAVEPOINT / RELEASE / ROLLBACK TO so an inner
    // failure rolls back only the inner scope and can be caught by the outer
    // transaction. (Previously a nested call failed with "cannot start a
    // transaction within a transaction".)
    template <typename F>
    auto transaction(F&& f) -> decltype(f()) {
        using R = decltype(f());
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const int depth = tx_depth_;
        std::string sp = "galaxy_sp_" + std::to_string(depth);
        std::string begin_sql = depth == 0 ? std::string("BEGIN IMMEDIATE") : ("SAVEPOINT " + sp);
        char* err = nullptr;
        if (sqlite3_exec(db_, begin_sql.c_str(), nullptr, nullptr, &err) != SQLITE_OK) {
            std::string msg = err ? err : "begin failed";
            if (err) sqlite3_free(err);
            throw std::runtime_error("sqlite " + std::string(depth == 0 ? "begin" : "savepoint") + ": " + msg);
        }
        ++tx_depth_;
        auto finish_ok = [&]() {
            --tx_depth_;
            if (depth == 0) {
                char* cerr = nullptr;
                if (sqlite3_exec(db_, "COMMIT", nullptr, nullptr, &cerr) != SQLITE_OK) {
                    std::string msg = cerr ? cerr : "commit failed";
                    if (cerr) sqlite3_free(cerr);
                    sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
                    throw std::runtime_error("sqlite commit: " + msg);
                }
            } else {
                std::string release_sql = "RELEASE SAVEPOINT " + sp;
                char* rerr = nullptr;
                if (sqlite3_exec(db_, release_sql.c_str(), nullptr, nullptr, &rerr) != SQLITE_OK) {
                    std::string msg = rerr ? rerr : "release failed";
                    if (rerr) sqlite3_free(rerr);
                    throw std::runtime_error("sqlite release: " + msg);
                }
            }
        };
        try {
            if constexpr (std::is_void_v<R>) {
                f();
                finish_ok();
                return;
            } else {
                R result = f();
                finish_ok();
                return result;
            }
        } catch (...) {
            if (tx_depth_ > depth) --tx_depth_;
            if (depth == 0) {
                sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
            } else {
                std::string rb_sql = "ROLLBACK TO SAVEPOINT " + sp;
                sqlite3_exec(db_, rb_sql.c_str(), nullptr, nullptr, nullptr);
                std::string rel_sql = "RELEASE SAVEPOINT " + sp;
                sqlite3_exec(db_, rel_sql.c_str(), nullptr, nullptr, nullptr);
            }
            throw;
        }
    }

    bool in_transaction() const { return tx_depth_ > 0; }
    sqlite3* raw() { return db_; }
    const std::string& path() const { return path_; }

private:
    sqlite3* db_ = nullptr;
    std::string path_;
    std::recursive_mutex mu_;
    int tx_depth_ = 0;
    void bind(sqlite3_stmt* stmt, const json& params);
};

}  // namespace galaxy
