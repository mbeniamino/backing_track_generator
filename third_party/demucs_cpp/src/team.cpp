// Part of the modified demucs.cpp copy in Backing Track Generator (not upstream).
// See team.hpp.

#include "team.hpp"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace demucscpp
{

namespace
{

thread_local thread_team *current_team = nullptr;

void relax()
{
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// The gaps between loops are mostly shorter than the time it takes to put a
// thread to sleep and wake it: look for work this many times before sleeping.
constexpr int SPINS = 2000;

} // namespace

struct thread_team::impl
{
    struct loop
    {
        const std::function<void(int)> *f;
        int n, next = 0, running = 0;
        std::exception_ptr error;
    };

    std::mutex mutex; // guards everything but `changes`
    std::condition_variable wake;
    std::vector<loop *> loops; // those with pieces left to start
    bool stop = false;
    std::atomic<unsigned> changes{0}; // new loop, or a loop finished
    std::vector<std::thread> threads;

    void changed()
    {
        changes.fetch_add(1, std::memory_order_release);
        wake.notify_all();
    }

    // Run one piece of `l`. `lock` is held before and after.
    void piece(loop *l, std::unique_lock<std::mutex> &lock)
    {
        const int i = l->next++;
        ++l->running;
        if (l->next >= l->n)
            loops.erase(std::find(loops.begin(), loops.end(), l));
        lock.unlock();
        std::exception_ptr error;
        try
        {
            (*l->f)(i);
        }
        catch (...)
        {
            error = std::current_exception();
        }
        lock.lock();
        if (error && !l->error)
        {
            l->error = error;
            if (l->next < l->n) // don't start the rest
            {
                l->next = l->n;
                loops.erase(std::find(loops.begin(), loops.end(), l));
            }
        }
        if (--l->running == 0 && l->next >= l->n)
            changed(); // `l` may be gone as soon as the lock is released
    }

    // Wait for something to change. `lock` is held before and after.
    void wait(std::unique_lock<std::mutex> &lock)
    {
        const unsigned seen = changes.load(std::memory_order_relaxed);
        lock.unlock();
        for (int i = 0;
             i < SPINS && changes.load(std::memory_order_acquire) == seen; ++i)
            relax();
        lock.lock();
        wake.wait(lock, [&] { return stop || changes.load() != seen; });
    }

    void work(thread_team *team, const std::function<void()> &init)
    {
        if (init)
            init();
        current_team = team;
        std::unique_lock<std::mutex> lock(mutex);
        while (!stop)
        {
            if (loops.empty())
                wait(lock);
            else
                piece(loops.back(), lock);
        }
    }
};

thread_team::thread_team(int threads, std::function<void()> init)
    : impl_(std::make_unique<impl>())
{
    for (int i = 1; i < threads; ++i)
        impl_->threads.emplace_back([this, init] { impl_->work(this, init); });
}

thread_team::~thread_team()
{
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->stop = true;
        impl_->changed();
    }
    for (std::thread &t : impl_->threads)
        t.join();
}

void thread_team::run(int n, const std::function<void(int)> &f)
{
    impl::loop l{&f, n, 0, 0, {}};
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->loops.push_back(&l);
    impl_->changed();
    while (l.next < l.n)
        impl_->piece(&l, lock);
    // While the last pieces finish, help with the other loops (among them,
    // those started by these pieces).
    while (l.running > 0)
    {
        if (impl_->loops.empty())
            impl_->wait(lock);
        else
            impl_->piece(impl_->loops.back(), lock);
    }
    lock.unlock();
    if (l.error)
        std::rethrow_exception(l.error);
}

team_scope::team_scope(thread_team *team) : previous_(current_team)
{
    current_team = team;
}

team_scope::~team_scope() { current_team = previous_; }

void parallel_for(int n, const std::function<void(int)> &f)
{
    if (current_team && n > 1)
    {
        current_team->run(n, f);
        return;
    }
    for (int i = 0; i < n; ++i)
        f(i);
}

} // namespace demucscpp
