#include "beats.h"

#include "beat_this.h"
#include "model_files.h"

#include "fsutil.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace btg {

namespace {

// numpy.searchsorted, side="left": first i with v[i] >= x.
long searchLeft(const std::vector<double> &v, double x)
{
    return long(std::lower_bound(v.begin(), v.end(), x) - v.begin());
}

// side="right": first i with v[i] > x.
long searchRight(const std::vector<double> &v, double x)
{
    return long(std::upper_bound(v.begin(), v.end(), x) - v.begin());
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Python's round(): halves to even (the default floating-point rounding mode).
long roundEven(double x)
{
    return long(std::nearbyint(x));
}

std::vector<double> pick(const std::vector<double> &v, const std::vector<long> &idx)
{
    std::vector<double> out;
    out.reserve(idx.size());
    for (long i : idx)
        out.push_back(v[std::size_t(i)]);
    return out;
}

QJsonArray toArray(const std::vector<double> &v)
{
    QJsonArray a;
    for (double x : v)
        a.append(std::round(x * 1e4) / 1e4);
    return a;
}

std::vector<double> fromArray(const QJsonValue &v)
{
    std::vector<double> out;
    for (const QJsonValue &x : v.toArray())
        out.push_back(x.toDouble());
    return out;
}

BeatGrid doubleTempo(const BeatGrid &g)
{
    const auto &b = g.beats();
    if (b.size() < 2)
        return g;
    std::vector<double> out(2 * b.size() - 1);
    for (std::size_t i = 0; i < b.size(); ++i) {
        out[2 * i] = b[i];
        if (i + 1 < b.size())
            out[2 * i + 1] = 0.5 * (b[i] + b[i + 1]);
    }
    return BeatGrid(std::move(out), pick(b, g.downbeatIndices()));
}

BeatGrid halveTempo(const BeatGrid &g)
{
    const auto &b = g.beats();
    if (b.size() < 2)
        return g;
    const std::vector<long> down = g.downbeatIndices();
    // Keep the beats with the same parity as the first downbeat, so bar starts survive.
    const long parity = down.empty() ? 0 : down.front() % 2;
    std::vector<double> kept, keptDowns;
    for (long i = parity; i < long(b.size()); i += 2)
        kept.push_back(b[std::size_t(i)]);
    for (long i : down)
        if ((i - parity) % 2 == 0)
            keptDowns.push_back(b[std::size_t(i)]);
    return BeatGrid(std::move(kept), std::move(keptDowns));
}

BeatGrid shiftHalf(const BeatGrid &g)
{
    const auto &b = g.beats();
    if (b.size() < 2)
        return g;
    std::vector<double> mids(b.size() - 1);
    for (std::size_t i = 0; i + 1 < b.size(); ++i)
        mids[i] = 0.5 * (b[i] + b[i + 1]);
    std::vector<long> idx; // each downbeat moves to the midpoint after it
    for (long i : g.downbeatIndices())
        if (i < long(mids.size()))
            idx.push_back(i);
    std::vector<double> downs = pick(mids, idx);
    return BeatGrid(std::move(mids), std::move(downs));
}

BeatGrid offsetBars(const BeatGrid &g, int k)
{
    if (k == 0 || g.beats().empty())
        return g;
    std::vector<long> idx;
    for (long i : g.downbeatIndices())
        if (i + k >= 0 && i + k < long(g.size()))
            idx.push_back(i + k);
    return BeatGrid(g.beats(), pick(g.beats(), idx));
}

// A short woodblock-like click: a decaying sine with a 1 ms attack.
std::vector<float> click(int sr, double freq, double level, double seconds = 0.045)
{
    std::vector<float> out(std::size_t(sr * seconds));
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double t = double(i) / sr;
        const double env = std::exp(-t * 90.0) * std::min(t / 0.001, 1.0);
        const double tone = std::sin(2 * std::numbers::pi * freq * t)
                            + 0.3 * std::sin(2 * std::numbers::pi * 2 * freq * t);
        out[i] = float(level * env * tone / 1.3);
    }
    return out;
}

} // namespace

// ----- Corrections -------------------------------------------------------------------

QJsonObject Corrections::toJson() const
{
    return {{QStringLiteral("tempo"), tempo},
            {QStringLiteral("half_beat"), halfBeat},
            {QStringLiteral("bar_offset"), barOffset}};
}

Corrections Corrections::fromJson(const QJsonObject &o)
{
    Corrections c;
    c.tempo = std::clamp(o.value(QLatin1String("tempo")).toInt(0), -2, 2);
    c.halfBeat = o.value(QLatin1String("half_beat")).toBool(false);
    c.barOffset = o.value(QLatin1String("bar_offset")).toInt(0);
    return c;
}

// ----- BeatGrid ---------------------------------------------------------------------

BeatGrid::BeatGrid(std::vector<double> beats, std::vector<double> downbeats)
    : m_beats(std::move(beats)), m_downbeats(std::move(downbeats))
{
}

std::vector<long> BeatGrid::downbeatIndices() const
{
    const long n = long(m_beats.size());
    std::vector<long> out;
    if (n == 0 || m_downbeats.empty())
        return out;
    for (double d : m_downbeats) {
        const long idx = std::clamp(searchLeft(m_beats, d), 0L, n - 1);
        const long prev = std::clamp(idx - 1, 0L, n - 1);
        const bool closerPrev = std::abs(m_beats[prev] - d) < std::abs(m_beats[idx] - d);
        out.push_back(closerPrev ? prev : idx);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<int> BeatGrid::beatNumbers() const
{
    const long n = long(m_beats.size());
    std::vector<int> numbers(std::size_t(n), 0);
    if (n == 0)
        return numbers;
    const std::vector<long> down = downbeatIndices();
    if (down.empty()) {
        for (long i = 0; i < n; ++i)
            numbers[i] = int(i % DefaultBeatsPerBar) + 1;
        return numbers;
    }
    for (std::size_t k = 0; k < down.size(); ++k) {
        const long end = k + 1 < down.size() ? down[k + 1] : n;
        for (long i = down[k]; i < end; ++i)
            numbers[i] = int(i - down[k] + 1);
    }
    const long first = down.front();
    if (first > 0) {
        const long bar = down.size() > 1 ? down[1] - down[0] : DefaultBeatsPerBar;
        for (long i = 0; i < first; ++i)
            numbers[i] = int(bar - ((first - i - 1) % bar));
    }
    return numbers;
}

int BeatGrid::beatsPerBarAt(double t) const
{
    const std::vector<long> down = downbeatIndices();
    if (down.size() < 2)
        return DefaultBeatsPerBar;
    const std::vector<double> downTimes = pick(m_beats, down);
    const long k = std::clamp(searchRight(downTimes, t + 1e-6) - 1, 0L, long(down.size()) - 2);
    const int len = int(down[k + 1] - down[k]);
    return len ? len : DefaultBeatsPerBar;
}

double BeatGrid::intervalAt(double t, int window) const
{
    const long n = long(m_beats.size());
    if (n < 2)
        throw BeatError(QStringLiteral("Not enough beats"));
    const long i = std::clamp(searchLeft(m_beats, t), 0L, n - 1);
    const long lo = std::max(0L, std::min(i - window / 2, n - 1 - window));
    std::vector<double> seg;
    for (long j = lo; j + 1 < std::min(n, lo + window + 1); ++j)
        seg.push_back(m_beats[j + 1] - m_beats[j]);
    return median(seg);
}

QJsonObject BeatGrid::toJson() const
{
    return {{QStringLiteral("beats"), toArray(m_beats)}, {QStringLiteral("downbeats"), toArray(m_downbeats)}};
}

BeatGrid BeatGrid::fromJson(const QJsonObject &o)
{
    return BeatGrid(fromArray(o.value(QLatin1String("beats"))), fromArray(o.value(QLatin1String("downbeats"))));
}

// ----- corrections and gaps -------------------------------------------------------------

BeatGrid applyCorrections(BeatGrid grid, const Corrections &c)
{
    for (int i = 0; i < c.tempo; ++i)
        grid = doubleTempo(grid);
    for (int i = 0; i < -c.tempo; ++i)
        grid = halveTempo(grid);
    if (c.halfBeat)
        grid = shiftHalf(grid);
    return offsetBars(grid, c.barOffset);
}

BeatGrid fillGaps(const BeatGrid &grid, double factor)
{
    const auto &b = grid.beats();
    if (b.size() < 4)
        return grid;
    std::vector<double> ibi(b.size() - 1);
    for (std::size_t i = 0; i + 1 < b.size(); ++i)
        ibi[i] = b[i + 1] - b[i];
    std::vector<double> out{b[0]};
    for (std::size_t i = 0; i < ibi.size(); ++i) {
        const double gap = ibi[i];
        std::vector<double> neigh;
        for (std::size_t j = i >= 4 ? i - 4 : 0; j < i; ++j)
            neigh.push_back(ibi[j]);
        for (std::size_t j = i + 1; j < std::min(ibi.size(), i + 5); ++j)
            neigh.push_back(ibi[j]);
        const double local = neigh.empty() ? gap : median(neigh);
        if (gap > factor * local) {
            const long n = roundEven(gap / local);
            for (long k = 1; k < n; ++k)
                out.push_back(b[i] + gap * double(k) / double(n));
        }
        out.push_back(b[i + 1]);
    }
    return BeatGrid(std::move(out), grid.downbeats());
}

// ----- detection and storage --------------------------------------------------------------

BeatGrid detectBeats(const AudioBuffer &mix, const QString &checkpoint, const ProgressFn &progress,
                     const CancelFlag *cancel)
{
    const QString message = QStringLiteral("Detecting beats…");
    if (progress)
        progress(std::nullopt, message);
    std::vector<double> beats, downbeats;
    try {
        const beat_this::Model model(checkpoint);
        checkCancel(cancel);
        const std::vector<float> spect = beat_this::spectrogram(beat_this::monoSignal(mix, cancel));
        checkCancel(cancel);
        const beat_this::Logits logits = model.predict(spect, 0, cancel, [&](double f) {
            if (progress)
                progress(f, message);
        });
        beat_this::pickPeaks(logits, &beats, &downbeats);
    } catch (const Cancelled &) {
        throw;
    } catch (const BeatError &) {
        throw;
    } catch (const Error &e) {
        throw BeatError(QStringLiteral("Beat detection failed: %1").arg(e.message()));
    } catch (const std::exception &e) { // e.g. out of memory
        throw BeatError(QStringLiteral("Beat detection failed: %1").arg(QString::fromUtf8(e.what())));
    }
    BeatGrid grid(std::move(beats), std::move(downbeats));
    if (grid.size() < 4)
        throw BeatError(QStringLiteral("No clear beat found in this song."));
    return grid;
}

BeatDetectFn defaultBeatDetector()
{
    return [](const AudioBuffer &mix, const ProgressFn &progress, const CancelFlag *cancel) {
        QString checkpoint;
        try {
            checkpoint = ensureBeatModel([&](std::optional<double> f, const QString &) {
                if (progress)
                    progress(f, QStringLiteral("Downloading the beat detection model (first use only)…"));
            }, cancel);
        } catch (const Cancelled &) {
            throw;
        } catch (const Error &e) {
            throw BeatError(e.message());
        }
        return detectBeats(mix, checkpoint, progress, cancel);
    };
}

bool isStubGrid(const BeatGrid &grid, const QString &detector)
{
    if (detector == StubBeatDetector)
        return true;
    if (!detector.isEmpty() || grid.size() < 4)
        return false;
    const auto &b = grid.beats();
    const auto &d = grid.downbeats();
    if (d.size() != (b.size() + DefaultBeatsPerBar - 1) / DefaultBeatsPerBar)
        return false;
    for (std::size_t k = 0; k < b.size(); ++k)
        if (std::abs(b[k] - 0.5 * double(k)) > 1e-4)
            return false;
    for (std::size_t k = 0; k < d.size(); ++k)
        if (std::abs(d[k] - b[k * DefaultBeatsPerBar]) > 1e-4)
            return false;
    return true;
}

BeatGrid stubBeats(const AudioBuffer &mix)
{
    // Stub: 120 BPM (a beat every 0.5 s) in 4/4, starting at 0 s.
    constexpr double interval = 0.5;
    const double duration = mix.seconds();
    std::vector<double> beats, downbeats;
    for (long k = 0; k * interval < duration; ++k) {
        beats.push_back(k * interval);
        if (k % DefaultBeatsPerBar == 0)
            downbeats.push_back(k * interval);
    }
    if (beats.size() < 4)
        throw BeatError(QStringLiteral("No clear beat found in this song."));
    return BeatGrid(std::move(beats), std::move(downbeats));
}

void writeBeatsFile(const QString &path, const BeatGrid &grid, const QString &detector)
{
    QJsonObject doc = grid.toJson();
    doc.insert(QStringLiteral("version"), BeatsVersion);
    doc.insert(QStringLiteral("detector"), detector);
    fs::writeFileAtomic(path, QJsonDocument(doc).toJson(QJsonDocument::Compact));
}

std::optional<BeatGrid> readBeatsFile(const QString &path, QString *detector)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return std::nullopt;
    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject())
        return std::nullopt;
    const QJsonObject o = doc.object();
    if (o.value(QLatin1String("version")).toInt(0) > BeatsVersion)
        return std::nullopt;
    if (detector)
        *detector = o.value(QLatin1String("detector")).toString();
    return BeatGrid::fromJson(o);
}

// ----- click synthesis ------------------------------------------------------------------------

AudioBuffer renderClicks(const std::vector<double> &times, const std::vector<bool> &accents, std::size_t length,
                         int sampleRate, double offset)
{
    const std::vector<float> accent = click(sampleRate, 1760.0, 0.85);
    const std::vector<float> normal = click(sampleRate, 1175.0, 0.55);
    std::vector<float> mono(length, 0.0f);
    for (std::size_t i = 0; i < times.size(); ++i) {
        const std::vector<float> &c = accents[i] ? accent : normal;
        const long start = roundEven((times[i] - offset) * sampleRate);
        const long a = std::max(start, 0L);
        const long b = std::min(start + long(c.size()), long(length));
        for (long k = a; k < b; ++k)
            mono[k] += c[k - start];
    }
    AudioBuffer out(length, sampleRate);
    for (std::size_t k = 0; k < length; ++k)
        out.samples[2 * k] = out.samples[2 * k + 1] = mono[k];
    return out;
}

AudioBuffer metronomeAudio(const BeatGrid &grid, std::size_t length, int sampleRate)
{
    std::vector<bool> accents;
    for (int n : grid.beatNumbers())
        accents.push_back(n == 1);
    return renderClicks(grid.beats(), accents, length, sampleRate);
}

CountIn countIn(const BeatGrid &grid, double position, int sampleRate, int bars)
{
    if (grid.size() < 2)
        throw BeatError(QStringLiteral("No beats"));
    const auto &b = grid.beats();
    const long i = std::min(searchLeft(b, position - 0.02), long(b.size()) - 1);
    double target = b[i];
    const double ibi = grid.intervalAt(target);
    const int perBar = grid.beatsPerBarAt(target);
    const int n = perBar * bars;
    int number = grid.beatNumbers()[i];
    if (target - ibi * n > position) {
        target = position;
        number = 1;
    }
    std::vector<double> times(n);
    std::vector<bool> accents(n);
    for (int k = 0; k < n; ++k) {
        times[k] = target - ibi * (n - k);
        const int m = ((number - 1 - n + k) % perBar + perBar) % perBar + 1; // Python's modulo
        accents[k] = m == 1;
    }
    const long length = roundEven((target - times[0]) * sampleRate);
    CountIn ci;
    ci.audio = renderClicks(times, accents, std::size_t(length + long(0.05 * sampleRate)), sampleRate, times[0]);
    ci.start = times[0];
    ci.beats = n;
    ci.tempo = 60.0 / ibi;
    return ci;
}

} // namespace btg
