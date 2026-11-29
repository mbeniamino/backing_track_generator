#pragma once

#include <QString>

#include <atomic>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>

namespace btg {

// Base of the app's errors. Messages are user-facing (shown in the UI).
class Error : public std::runtime_error
{
public:
    explicit Error(const QString &message) : std::runtime_error(message.toStdString()) {}
    QString message() const { return QString::fromStdString(what()); }
};

// Thrown by long operations when their cancel flag gets set.
class Cancelled : public std::exception
{
public:
    const char *what() const noexcept override { return "cancelled"; }
};

using CancelFlag = std::atomic<bool>;

inline void checkCancel(const CancelFlag *cancel)
{
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw Cancelled();
}

// Progress of a long operation: fraction in [0, 1] (nullopt: indeterminate) and
// a short message.
using ProgressFn = std::function<void(std::optional<double> fraction, const QString &message)>;

} // namespace btg
