#include "separation.h"

#include "resample.h"

#include "model.hpp" // demucs.cpp
#include "team.hpp"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace btg {

namespace {

QString readText(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        throw ModelError(QStringLiteral("Could not open %1: %2").arg(path, f.errorString()));
    return QString::fromUtf8(f.readAll());
}

// Checks the model's constructor arguments (stored as JSON in the safetensors
// metadata) against what demucs.cpp implements; returns the source names.
QStringList checkModelConfig(const SafeTensors &st, const QString &file)
{
    auto unsupported = [&](const QString &why) {
        return ModelError(QStringLiteral("%1: unsupported model (%2).").arg(file, why));
    };
    const QString klass = st.metadata().value(QStringLiteral("klass"));
    if (klass != QLatin1String("demucs.htdemucs.HTDemucs"))
        throw unsupported(QStringLiteral("class %1").arg(klass.isEmpty() ? QStringLiteral("unknown") : klass));
    const QJsonObject kw = QJsonDocument::fromJson(st.metadata().value(QStringLiteral("kwargs")).toUtf8()).object();

    QStringList sources;
    for (const QJsonValue &v : kw.value(QLatin1String("sources")).toArray())
        sources << v.toString();
    if (sources.size() != 4 && sources.size() != 6)
        throw unsupported(QStringLiteral("%1 sources").arg(sources.size()));
    if (kw.value(QLatin1String("samplerate")).toInt() != demucscpp::SUPPORTED_SAMPLE_RATE)
        throw unsupported(QStringLiteral("sample rate"));
    if (kw.value(QLatin1String("audio_channels")).toInt() != 2)
        throw unsupported(QStringLiteral("channels"));
    if (kw.value(QLatin1String("nfft")).toInt() != demucscpp::FFT_WINDOW_SIZE)
        throw unsupported(QStringLiteral("FFT size"));
    const QJsonObject seg = kw.value(QLatin1String("segment")).toObject();
    const double segment = seg.value(QLatin1String("numerator")).toDouble()
                           / std::max(1.0, seg.value(QLatin1String("denominator")).toDouble());
    if (std::abs(segment - demucscpp::SEGMENT_LEN_SECS) > 1e-3)
        throw unsupported(QStringLiteral("segment length"));
    return sources;
}

// Measured: ~0.5 GB per worker (its segment buffers and temporaries), plus
// ~1.5 GB for a 4-minute song's input and outputs.
constexpr double WorkerBytes = 0.5 * (1u << 30);
constexpr double SongBytes = 1.5 * (1u << 30);

// Physical cores, or 0 if unknown (Linux: from the CPU topology in sysfs).
int physicalCores()
{
#ifdef __linux__
    QSet<QString> cores;
    const QDir cpus(QStringLiteral("/sys/devices/system/cpu"));
    const QStringList entries = cpus.entryList({QStringLiteral("cpu[0-9]*")}, QDir::Dirs);
    for (const QString &cpu : entries) {
        QFile f(cpus.filePath(cpu + QStringLiteral("/topology/thread_siblings_list")));
        if (f.open(QIODevice::ReadOnly))
            cores.insert(QString::fromLatin1(f.readAll()).trimmed());
    }
    return int(cores.size());
#else
    return 0;
#endif
}

// Memory available to new allocations, or 0 if unknown.
double availableMemory()
{
#ifdef __linux__
    QFile f(QStringLiteral("/proc/meminfo"));
    if (f.open(QIODevice::ReadOnly)) {
        for (const QByteArray &line : f.readAll().split('\n')) {
            if (line.startsWith("MemAvailable:"))
                return line.mid(13).trimmed().split(' ').value(0).toDouble() * 1024.0;
        }
    }
#endif
    return 0;
}

} // namespace

int SeparationModel::defaultThreads()
{
    int threads = physicalCores();
    if (threads <= 0)
        threads = int(std::max(1u, std::thread::hardware_concurrency()));
    if (const double avail = availableMemory(); avail > 0)
        threads = std::min(threads, std::max(1, int((avail / 2 - SongBytes) / WorkerBytes)));
    return std::max(1, threads);
}

QStringList SeparationModel::bagModels(const QString &yamlText)
{
    // Flow style: "models: ['a', 'b']"; block style: "models:\n- a\n- b".
    static const QRegularExpression flow(QStringLiteral(R"(^models:\s*\[([^\]]*)\])"),
                                         QRegularExpression::MultilineOption);
    static const QRegularExpression block(QStringLiteral(R"(^models:\s*\n((?:\s*-\s*\S+\s*\n?)+))"),
                                          QRegularExpression::MultilineOption);
    QString items;
    QRegularExpressionMatch m = flow.match(yamlText);
    if (m.hasMatch()) {
        items = m.captured(1).replace(QLatin1Char(','), QLatin1Char('\n'));
    } else if ((m = block.match(yamlText)).hasMatch()) {
        items = m.captured(1);
    }
    QStringList out;
    for (QString item : items.split(QLatin1Char('\n'), Qt::SkipEmptyParts)) {
        item = item.trimmed();
        if (item.startsWith(QLatin1Char('-')))
            item = item.mid(1).trimmed();
        item.remove(QLatin1Char('\'')).remove(QLatin1Char('"'));
        if (!item.isEmpty())
            out << item;
    }
    return out;
}

SeparationModel::SeparationModel(const QString &modelDir, const QString &name) : m_name(name)
{
    const QDir dir(modelDir);
    const QString yamlFile = dir.filePath(name + QStringLiteral(".yaml"));
    const QString yaml = readText(yamlFile);
    const QStringList sigs = bagModels(yaml);
    if (sigs.isEmpty())
        throw ModelError(QStringLiteral("%1 lists no model.").arg(yamlFile));
    // A bag of several models averages their outputs with per-source weights
    // (e.g. htdemucs_ft): not implemented.
    if (sigs.size() != 1 || yaml.contains(QRegularExpression(QStringLiteral("^weights:"),
                                                              QRegularExpression::MultilineOption)))
        throw ModelError(QStringLiteral("Model %1 is a bag of several models, which isn't supported.").arg(name));

    const QString file = dir.filePath(sigs.first() + QStringLiteral(".safetensors"));
    const SafeTensors st(file);
    m_sources = checkModelConfig(st, QDir::toNativeSeparators(file));
    m_sampleRate = demucscpp::SUPPORTED_SAMPLE_RATE;

    // demucs.cpp takes float16 tensors with their size-1 dimensions removed
    // (like the ggml files it was written for).
    std::map<std::string, demucscpp::tensor_view> views;
    std::vector<std::vector<Eigen::half>> copies; // for data not aligned for Eigen::half
    for (const auto &[tname, t] : st.tensors()) {
        if (t.dtype != QLatin1String("F16"))
            throw ModelError(QStringLiteral("%1: tensor %2 is %3, expected F16.")
                                 .arg(file, QString::fromStdString(tname), t.dtype));
        demucscpp::tensor_view view;
        for (std::int64_t d : t.shape)
            if (d != 1)
                view.shape.push_back(int(d));
        if (reinterpret_cast<std::uintptr_t>(t.data) % alignof(Eigen::half) == 0) {
            view.data = reinterpret_cast<const Eigen::half *>(t.data);
        } else {
            copies.emplace_back(t.size / sizeof(Eigen::half));
            std::memcpy(copies.back().data(), t.data, t.size);
            view.data = copies.back().data();
        }
        views.emplace(tname, std::move(view));
    }
    m_model = std::make_unique<demucscpp::demucs_model>();
    try {
        demucscpp::load_demucs_model(views, int(m_sources.size()), m_model.get());
    } catch (const demucscpp::model_load_error &e) {
        throw ModelError(QStringLiteral("%1: %2").arg(QDir::toNativeSeparators(file), QString::fromUtf8(e.what())));
    }
}

SeparationModel::~SeparationModel() = default;

std::vector<Stem> SeparationModel::separate(const AudioBuffer &mix, const SeparationOptions &options,
                                            const ProgressFn &progress, const CancelFlag *cancel) const
{
    const AudioBuffer audio = resampleTo(mix, m_sampleRate, cancel);
    const Eigen::Index frames = Eigen::Index(audio.frames());
    if (frames == 0)
        throw SeparationError(QStringLiteral("No audio to separate."));

    Eigen::MatrixXf input(2, frames);
    for (Eigen::Index i = 0; i < frames; ++i) {
        input(0, i) = audio.samples[2 * i];
        input(1, i) = audio.samples[2 * i + 1];
    }

    demucscpp::inference_options opts;
    opts.threads = options.threads > 0 ? options.threads : defaultThreads();
    opts.seed = options.seed;
    opts.shift_offset = options.shiftOffset;

    double reported = -1.0;
    const QString message = QStringLiteral("Separating…");
    auto cb = [&](float fraction, const std::string &) {
        checkCancel(cancel); // throws Cancelled: rethrown by demucs_inference
        if (progress && fraction > reported + 0.005) {
            reported = fraction;
            progress(fraction, message);
        }
    };
    if (progress)
        progress(0.0, message);

    Eigen::Tensor3dXf out;
    try {
        out = demucscpp::demucs_inference(*m_model, input, cb, opts);
    } catch (const Cancelled &) {
        throw;
    } catch (const std::bad_alloc &) {
        throw SeparationError(QStringLiteral("Not enough memory to separate this song."));
    } catch (const std::exception &e) {
        throw SeparationError(QStringLiteral("Separation failed: %1").arg(QString::fromUtf8(e.what())));
    }

    std::vector<Stem> stems;
    for (int s = 0; s < int(m_sources.size()); ++s) {
        Stem stem{m_sources[s], AudioBuffer(std::size_t(frames), m_sampleRate)};
        float *dst = stem.audio.samples.data();
        for (Eigen::Index i = 0; i < frames; ++i) {
            dst[2 * i] = out(s, 0, i);
            dst[2 * i + 1] = out(s, 1, i);
        }
        stems.push_back(std::move(stem));
    }
    if (progress)
        progress(1.0, message);
    return stems;
}

struct SegmentSeparator::Buffers
{
    Buffers(int sources, int threads, std::function<void()> threadInit)
        : segment(2, segmentFrames(), sources), stft(segment.padded_segment_samples),
          team(threads, std::move(threadInit))
    {
    }
    demucscpp::demucs_segment_buffers segment;
    demucscpp::stft_buffers stft;
    demucscpp::thread_team team;
};

int SegmentSeparator::segmentFrames()
{
    return int(demucscpp::SEGMENT_LEN_SECS * demucscpp::SUPPORTED_SAMPLE_RATE);
}

int SegmentSeparator::defaultThreads()
{
    int cores = physicalCores();
    if (cores <= 0)
        cores = int(std::thread::hardware_concurrency());
    return std::clamp(cores, 1, 12);
}

SegmentSeparator::SegmentSeparator(std::shared_ptr<const SeparationModel> model, int threads,
                                   std::function<void()> threadInit)
    : m_model(std::move(model)),
      m_buffers(std::make_unique<Buffers>(int(m_model->sources().size()), threads, std::move(threadInit)))
{
}

SegmentSeparator::~SegmentSeparator() = default;

std::vector<float> SegmentSeparator::run(const float *in, int first, int n, const CancelFlag *cancel)
{
    const int frames = segmentFrames(), sources = int(m_model->sources().size());
    // Normalise as Demucs does, but from where the sound starts: the silence
    // before a song would otherwise make its first seconds look too loud.
    int from = 0;
    while (from < frames && in[2 * from] == 0.0f && in[2 * from + 1] == 0.0f)
        ++from;
    std::vector<float> out(std::size_t(sources) * 2 * n, 0.0f);
    if (from == frames)
        return out;
    double sum = 0, squares = 0;
    for (int i = from; i < frames; ++i) {
        const double v = 0.5 * (double(in[2 * i]) + in[2 * i + 1]);
        sum += v;
        squares += v * v;
    }
    const double count = frames - from, mean = sum / count;
    const double variance = squares / count - mean * mean;
    const float scale = variance > 1e-16 ? float(std::sqrt(variance)) : 1.0f;

    demucscpp::demucs_segment_buffers &b = m_buffers->segment;
    for (int i = 0; i < frames; ++i)
        for (int c = 0; c < 2; ++c)
            b.mix(c, i) = i < from ? 0.0f : (in[2 * i + c] - float(mean)) / scale;
    // The decoder works on the end of the segment only, if that is enough:
    // at least 3 s, as the quality drops with less (measured: with 3 s it
    // doesn't, except for a little more residue in stems that are silent), and
    // some margin before `first`.
    constexpr int MinTail = 128, Margin = 16;
    const int tail = b.nb_stft_frames - (first - b.pad) / demucscpp::FFT_HOP_SIZE + Margin;
    try {
        const demucscpp::team_scope scope(&m_buffers->team);
        demucscpp::model_inference(
            *m_model->m_model, b, m_buffers->stft, [cancel](float, const std::string &) { checkCancel(cancel); }, 0.0f,
            1.0f, std::max(MinTail, tail));
    } catch (const Cancelled &) {
        throw;
    } catch (const std::exception &e) {
        throw SeparationError(QStringLiteral("Separation failed: %1").arg(QString::fromUtf8(e.what())));
    }
    float *dst = out.data();
    for (int s = 0; s < sources; ++s)
        for (int i = first; i < first + n; ++i)
            for (int c = 0; c < 2; ++c)
                *dst++ = b.targets_out(s, c, i) * scale + float(mean / sources);
    return out;
}

} // namespace btg
