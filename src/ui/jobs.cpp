#include "jobs.h"

#include "model_files.h"
#include "stem_cache.h"

namespace btg {

SeparationJob::SeparationJob(QString input, QString stemDir, BeatDetectFn detectBeats, QObject *parent)
    : QObject(parent), m_input(std::move(input)), m_stemDir(std::move(stemDir)), m_detectBeats(std::move(detectBeats))
{
}

SeparationJob::~SeparationJob()
{
    cancel();
}

void SeparationJob::start()
{
    m_thread = QThread::create([this] {
        auto report = [this](std::optional<double> f, const QString &msg) { Q_EMIT progress(f.value_or(-1), msg); };
        try {
            const QString modelDir = ensureModel(DefaultModel, [&](std::optional<double> f, const QString &) {
                report(f, QStringLiteral("Downloading the separation model (first use only)…"));
            }, &m_cancel);
            separateToCache(m_input, m_stemDir, modelDir, DefaultModel, {}, report, &m_cancel, m_detectBeats);
            Q_EMIT finished(m_stemDir);
        } catch (const Cancelled &) {
        } catch (const Error &e) {
            if (!m_cancel)
                Q_EMIT failed(e.message());
        } catch (const std::exception &e) {
            if (!m_cancel)
                Q_EMIT failed(QString::fromUtf8(e.what()));
        }
    });
    m_thread->start();
}

void SeparationJob::cancel()
{
    m_cancel = true;
    if (m_thread) {
        m_thread->wait();
        delete m_thread;
        m_thread = nullptr;
    }
}

BeatJob::BeatJob(std::vector<AudioPtr> tracks, QString beatsFile, BeatDetectFn detect, QObject *parent)
    : QObject(parent), m_tracks(std::move(tracks)), m_beatsFile(std::move(beatsFile)), m_detect(std::move(detect))
{
}

BeatJob::~BeatJob()
{
    cancel();
}

void BeatJob::start()
{
    m_thread = QThread::create([this] {
        try {
            // the mix: the sum of the tracks
            AudioBuffer mix;
            for (const AudioPtr &t : m_tracks) {
                if (mix.empty()) {
                    mix = *t;
                    continue;
                }
                const std::size_t n = std::min(mix.samples.size(), t->samples.size());
                for (std::size_t i = 0; i < n; ++i)
                    mix.samples[i] += t->samples[i];
            }
            m_tracks.clear();
            if (mix.empty())
                throw BeatError(QStringLiteral("No audio to analyse."));
            m_grid = m_detect(mix, [this](std::optional<double> f, const QString &msg) {
                Q_EMIT progress(f.value_or(-1), msg);
            }, &m_cancel);
            if (!m_beatsFile.isEmpty())
                writeBeatsFile(m_beatsFile, m_grid);
            if (!m_cancel)
                Q_EMIT finished();
        } catch (const Cancelled &) {
        } catch (const Error &e) {
            if (!m_cancel)
                Q_EMIT failed(e.message());
        } catch (const std::exception &e) {
            if (!m_cancel)
                Q_EMIT failed(QString::fromUtf8(e.what()));
        }
    });
    m_thread->start();
}

void BeatJob::cancel()
{
    m_cancel = true;
    if (m_thread) {
        m_thread->wait();
        delete m_thread;
        m_thread = nullptr;
    }
}

TransposeJob::TransposeJob(std::vector<NamedAudio> tracks, double semitones, int speed, QObject *parent)
    : QObject(parent), m_tracks(std::move(tracks)), m_semitones(semitones), m_speed(speed)
{
}

TransposeJob::~TransposeJob()
{
    cancel();
}

void TransposeJob::start()
{
    m_thread = std::thread([this] {
        try {
            m_result = transposeTracks(m_tracks, m_semitones, m_speed, [this](double f) { Q_EMIT progress(f); },
                                       &m_cancel);
            if (!m_cancel)
                Q_EMIT finished();
        } catch (const Cancelled &) {
        } catch (const std::exception &e) {
            if (!m_cancel)
                Q_EMIT failed(QString::fromUtf8(e.what()));
        }
        Q_EMIT done();
    });
}

void TransposeJob::cancel()
{
    m_cancel = true;
    if (m_thread.joinable() && std::this_thread::get_id() != m_thread.get_id())
        m_thread.join();
}

} // namespace btg
