#pragma once

#include "audio.h"
#include "errors.h"
#include "safetensors.h"

#include <QString>
#include <QStringList>

#include <memory>
#include <vector>

namespace demucscpp {
struct demucs_model;
}

namespace btg {

inline const QString DefaultModel = QStringLiteral("htdemucs_6s"); // vocals, drums, bass, guitar, piano, other

class SeparationError : public Error
{
public:
    using Error::Error;
};

struct Stem
{
    QString name;
    AudioBuffer audio;
};

struct SeparationOptions
{
    int threads = 0; // segments separated in parallel; 0 = defaultThreads()
    unsigned int seed = 0; // seeds the random time shift (reproducible results)
    int shiftOffset = -1; // fixed time shift in samples (0 .. 22049), or -1: random
};

// A Demucs model loaded from a folder holding the files of its Hugging Face
// repository: `<name>.yaml` (the bag of models) and `<signature>.safetensors`.
class SeparationModel
{
public:
    SeparationModel(const QString &modelDir, const QString &name = DefaultModel);
    ~SeparationModel();
    SeparationModel(const SeparationModel &) = delete;
    SeparationModel &operator=(const SeparationModel &) = delete;

    const QString &name() const { return m_name; }
    const QStringList &sources() const { return m_sources; }
    int sampleRate() const { return m_sampleRate; }

    // Separate a stereo mix (resampled to the model's rate if needed). The
    // stems are in the model's source order, at the model's sample rate.
    std::vector<Stem> separate(const AudioBuffer &mix, const SeparationOptions &options = {},
                               const ProgressFn &progress = {}, const CancelFlag *cancel = nullptr) const;

    // Default number of parallel workers: one per physical core (more doesn't
    // help: 24 workers on 12 cores are no faster than 12), limited so that the
    // workers (about 0.5 GB each) use at most half of the available memory.
    static int defaultThreads();

    // Signatures listed by a bag-of-models yaml file (e.g. "models: ['5c90dfd2']").
    static QStringList bagModels(const QString &yamlText);

private:
    friend class SegmentSeparator;
    QString m_name;
    QStringList m_sources;
    int m_sampleRate = 0;
    std::unique_ptr<demucscpp::demucs_model> m_model;
};

// Separates one model segment (7.8 s) at a time, for live use, with its own
// buffers (about 0.5 GB): one per thread. Each run() uses one core.
class SegmentSeparator
{
public:
    static int segmentFrames();

    explicit SegmentSeparator(std::shared_ptr<const SeparationModel> model);
    ~SegmentSeparator();

    // `in`: segmentFrames() interleaved stereo frames. Returns frames
    // [first, first + n) of each stem, interleaved stereo, one stem after the
    // other, in the model's source order. Throws Cancelled, SeparationError.
    std::vector<float> run(const float *in, int first, int n, const CancelFlag *cancel = nullptr);

private:
    struct Buffers;
    std::shared_ptr<const SeparationModel> m_model;
    std::unique_ptr<Buffers> m_buffers;
};

} // namespace btg
