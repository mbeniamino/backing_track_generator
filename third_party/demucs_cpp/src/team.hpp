// Part of the modified demucs.cpp copy in Backing Track Generator (not upstream):
// several threads working on one segment.
//
// The inference splits its loops with parallel_for(). Without a team (the
// default: separating whole songs runs one segment per thread instead) it is a
// plain loop. The pieces never depend on the number of threads, so neither do
// the results, to the last bit.

#ifndef DEMUCS_TEAM_HPP
#define DEMUCS_TEAM_HPP

#include <algorithm>
#include <functional>
#include <memory>

namespace demucscpp
{

class thread_team
{
  public:
    // `threads` includes the one that calls parallel_for(); `init` runs at the
    // start of each of the others.
    explicit thread_team(int threads, std::function<void()> init = {});
    ~thread_team();
    thread_team(const thread_team &) = delete;
    thread_team &operator=(const thread_team &) = delete;

    void run(int n, const std::function<void(int)> &f);

  private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

// The calling thread uses `team` (may be null) while this object exists.
class team_scope
{
  public:
    explicit team_scope(thread_team *team);
    ~team_scope();
    team_scope(const team_scope &) = delete;
    team_scope &operator=(const team_scope &) = delete;

  private:
    thread_team *previous_;
};

// f(0) ... f(n - 1), in any order, at the same time if there is a team. May be
// nested. Rethrows the first exception, once everything has stopped.
void parallel_for(int n, const std::function<void(int)> &f);

// f(begin, end) over [0, n) in pieces of `chunk` (the last may be shorter).
template <typename F> void parallel_chunks(long n, long chunk, F &&f)
{
    parallel_for(int((n + chunk - 1) / chunk), [&](int i)
                 { f(i * chunk, std::min(n, (i + 1) * chunk)); });
}

} // namespace demucscpp

#endif // DEMUCS_TEAM_HPP
