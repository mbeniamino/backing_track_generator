// Part of the modified demucs.cpp copy in Backing Track Generator (not upstream).
//
// Opt-in profiling: build with -DDEMUCS_PROFILE to time named scopes; without
// it the macro compiles to nothing. Single-threaded use only (run the inference
// with one thread when profiling).

#ifndef DEMUCS_PROFILE_HPP
#define DEMUCS_PROFILE_HPP

#ifdef DEMUCS_PROFILE

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace demucscpp::profile
{
struct entry
{
    double seconds = 0.0;
    long calls = 0;
};
inline std::map<std::string, entry> entries;

class scope
{
  public:
    explicit scope(std::string name)
        : name_(std::move(name)), start_(std::chrono::steady_clock::now())
    {
    }
    ~scope()
    {
        entry &e = entries[name_];
        e.seconds += std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start_)
                         .count();
        e.calls++;
    }

  private:
    std::string name_;
    std::chrono::steady_clock::time_point start_;
};

// Successive checkpoints inside a function: lap("x") records the time since
// the previous checkpoint as "<prefix>/x".
class laps
{
  public:
    explicit laps(std::string prefix)
        : prefix_(std::move(prefix)), last_(std::chrono::steady_clock::now())
    {
    }
    void lap(const char *name)
    {
        auto now = std::chrono::steady_clock::now();
        entry &e = entries[prefix_ + "/" + name];
        e.seconds += std::chrono::duration<double>(now - last_).count();
        e.calls++;
        last_ = now;
    }

  private:
    std::string prefix_;
    std::chrono::steady_clock::time_point last_;
};

inline void report(double total_seconds)
{
    std::vector<std::pair<std::string, entry>> v(entries.begin(), entries.end());
    std::sort(v.begin(), v.end(), [](auto &a, auto &b)
              { return a.second.seconds > b.second.seconds; });
    for (auto &[name, e] : v)
    {
        std::printf("%8.3f s %5.1f %% %7ld  %s\n", e.seconds,
                    100.0 * e.seconds / total_seconds, e.calls, name.c_str());
    }
}
} // namespace demucscpp::profile

#define DEMUCS_PROFILE_CAT2(a, b) a##b
#define DEMUCS_PROFILE_CAT(a, b) DEMUCS_PROFILE_CAT2(a, b)
#define DEMUCS_PROFILE_SCOPE(name)                                             \
    ::demucscpp::profile::scope DEMUCS_PROFILE_CAT(demucs_profile_, __LINE__)( \
        name)

#define DEMUCS_PROFILE_LAPS(var, prefix) ::demucscpp::profile::laps var(prefix)
#define DEMUCS_PROFILE_LAP(var, name) var.lap(name)

#else

#define DEMUCS_PROFILE_LAPS(var, prefix)                                       \
    do                                                                         \
    {                                                                          \
    } while (0)
#define DEMUCS_PROFILE_LAP(var, name)                                          \
    do                                                                         \
    {                                                                          \
    } while (0)
#define DEMUCS_PROFILE_SCOPE(name)                                             \
    do                                                                         \
    {                                                                          \
    } while (0)

#endif

#endif // DEMUCS_PROFILE_HPP
