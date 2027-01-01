#include "transpose.h"

#include "stretch.h"
#include "threadpool.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <future>

namespace btg {

long long processedLength(long long frames, int speed)
{
    return (long long)std::nearbyint(double(frames) * 100.0 / speed);
}

std::vector<AudioPtr> transposeTracks(const std::vector<NamedAudio> &tracks, double semitones, int speed,
                                      const std::function<void(double)> &progress, const CancelFlag *cancel)
{
    std::vector<AudioPtr> results(tracks.size());
    if (semitones == 0 && speed == 100) {
        for (std::size_t i = 0; i < tracks.size(); ++i)
            results[i] = tracks[i].audio;
        return results;
    }

    CancelFlag abort{false}; // stops every track: set on cancel or when one fails
    std::vector<std::atomic<double>> fractions(tracks.size());
    for (auto &f : fractions)
        f = 0.0;
    std::exception_ptr error;
    {
        const int hw = int(std::max(1u, std::thread::hardware_concurrency()));
        ThreadPool pool(std::min(int(tracks.size()), hw));
        std::vector<std::future<void>> futures;
        for (std::size_t i = 0; i < tracks.size(); ++i) {
            futures.push_back(pool.submit([&, i] {
                const NamedAudio &t = tracks[i];
                AudioBuffer y = shift(*t.audio, semitones, speed, profileFor(t.name), &abort,
                                      [&fractions, i](double f) { fractions[i] = f; });
                // Pad or trim to exactly the processed length, so all tracks stay aligned.
                y.samples.resize(std::size_t(2 * processedLength((long long)t.audio->frames(), speed)), 0.0f);
                results[i] = std::make_shared<const AudioBuffer>(std::move(y));
                fractions[i] = 1.0;
            }));
        }

        // Report progress from the caller's thread; stop everything on the first failure.
        std::vector<bool> collected(futures.size(), false);
        std::size_t done = 0;
        double reported = -1;
        while (done < futures.size()) {
            for (std::size_t i = 0; i < futures.size(); ++i) {
                if (collected[i] || futures[i].wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
                    continue;
                collected[i] = true;
                ++done;
                try {
                    futures[i].get();
                } catch (...) {
                    if (!error)
                        error = std::current_exception();
                    abort = true;
                }
            }
            if (cancel && *cancel)
                abort = true;
            if (progress && !error && !abort) {
                double overall = 0;
                for (auto &fr : fractions)
                    overall += fr;
                overall /= double(fractions.size());
                if (overall > reported) {
                    progress(overall);
                    reported = overall;
                }
            }
            if (done < futures.size())
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    } // the pool joins its threads here
    checkCancel(cancel);
    if (error)
        std::rethrow_exception(error);
    return results;
}

// ----- TranspositionCache --------------------------------------------------------------

TranspositionCache::TranspositionCache(std::vector<NamedAudio> originals, int maxVersions)
    : m_originals(std::move(originals)), m_maxVersions(maxVersions)
{
}

std::optional<std::vector<AudioPtr>> TranspositionCache::get(const Version &version)
{
    if (version == OriginalVersion) {
        std::vector<AudioPtr> out;
        for (const NamedAudio &t : m_originals)
            out.push_back(t.audio);
        return out;
    }
    for (auto it = m_versions.begin(); it != m_versions.end(); ++it) {
        if (it->first == version) {
            m_versions.splice(m_versions.end(), m_versions, it); // most recently used
            return m_versions.back().second;
        }
    }
    return std::nullopt;
}

void TranspositionCache::put(const Version &version, std::vector<AudioPtr> datas)
{
    if (version == OriginalVersion)
        return;
    m_versions.remove_if([&](const auto &v) { return v.first == version; });
    m_versions.emplace_back(version, std::move(datas));
    while (int(m_versions.size()) > m_maxVersions)
        m_versions.pop_front();
}

std::vector<Version> TranspositionCache::cached() const
{
    std::vector<Version> out{OriginalVersion};
    for (const auto &v : m_versions)
        out.push_back(v.first);
    return out;
}

} // namespace btg
