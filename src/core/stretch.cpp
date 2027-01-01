#include "stretch.h"

#include <unsupported/Eigen/FFT>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>

namespace btg {

using namespace stretch;
using cfloat = std::complex<float>;

namespace {

constexpr double TwoPi = 2 * std::numbers::pi;

// numpy's round (and Python's): halves to even.
double roundEven(double x)
{
    return std::nearbyint(x);
}

// The fractions Fraction(2 ** (s / 12)).limit_denominator(512), for s = -12 ..
// 12 in steps of half a semitone (the whole ones: as in the Python app).
constexpr PitchFraction PitchTable[49] = {
    {1, 2}, {123, 239}, {98, 185}, {247, 453}, {55, 98}, {264, 457}, {22, 37},
    {112, 183}, {143, 227}, {308, 475}, {295, 442}, {327, 476}, {239, 338}, {238, 327},
    {221, 295}, {347, 450}, {277, 349}, {183, 224}, {37, 44}, {103, 119}, {49, 55},
    {453, 494}, {185, 196}, {273, 281}, {1, 1}, {281, 273}, {196, 185}, {494, 453},
    {55, 49}, {528, 457}, {44, 37}, {519, 424}, {635, 504}, {616, 475}, {295, 221},
    {327, 238}, {577, 408}, {476, 327}, {442, 295}, {475, 308}, {781, 492}, {665, 407},
    {37, 22}, {869, 502}, {841, 472}, {453, 247}, {185, 98}, {546, 281}, {2, 1},
};

// For each bin, the index of the nearest spectral peak (a bin louder than its
// two neighbours on each side).
void nearestPeaks(const std::vector<float> &mag, std::vector<int> &near)
{
    const int bins = int(mag.size());
    auto at = [&](int b) { return b < 0 || b >= bins ? -1.0f : mag[b]; };
    std::vector<char> peak(bins);
    bool any = false;
    for (int b = 0; b < bins; ++b) {
        const float c = mag[b];
        peak[b] = c > at(b - 1) && c >= at(b + 1) && c > at(b - 2) && c >= at(b + 2);
        any = any || peak[b];
    }
    if (!any)
        peak[0] = 1; // silent frame: lock everything to DC (phases don't matter)
    std::vector<int> left(bins), right(bins);
    int last = -1;
    for (int b = 0; b < bins; ++b)
        left[b] = last = peak[b] ? b : last;
    int next = 2 * bins;
    for (int b = bins - 1; b >= 0; --b)
        right[b] = next = peak[b] ? b : next;
    near.resize(bins);
    for (int b = 0; b < bins; ++b) {
        const bool useLeft = right[b] >= bins || (left[b] >= 0 && b - left[b] <= right[b] - b);
        near[b] = useLeft ? left[b] : right[b];
    }
}

} // namespace

StretchProfile profileFor(const QString &name)
{
    if (name == QLatin1String("drums"))
        return {0.023};
    if (name == QLatin1String("bass"))
        return {0.093};
    if (name == QLatin1String("vocals"))
        return {0.046, true, true};
    return {};
}

int windowSize(int sampleRate, const StretchProfile &profile)
{
    return std::max(256, 1 << int(roundEven(std::log2(profile.windowS * sampleRate))));
}

PitchFraction pitchFraction(double semitones)
{
    return PitchTable[std::lround((std::clamp<double>(semitones, MinSemitones, MaxSemitones) - MinSemitones) * 2)];
}

namespace {

class BufferInput : public ShifterInput
{
public:
    explicit BufferInput(const AudioBuffer &x) : m_x(x) {}
    explicit BufferInput(std::shared_ptr<const AudioBuffer> x) : m_owner(std::move(x)), m_x(*m_owner) {}
    int sampleRate() const override { return m_x.sampleRate; }
    void read(long long pos, int n, int c, float *out) const override
    {
        const long long len = (long long)m_x.frames();
        const float *x = m_x.samples.data();
        for (int i = 0; i < n; ++i) {
            const long long p = pos + i;
            out[i] = p >= 0 && p < len ? x[2 * p + c] : 0.0f;
        }
    }

private:
    std::shared_ptr<const AudioBuffer> m_owner;
    const AudioBuffer &m_x;
};

} // namespace

// ----- phase vocoder -------------------------------------------------------------

// Phase-vocoder state. Produces the stretched signal block by block, starting
// at any synthesis frame `start` (with fresh phases there); the input is read
// at random, so any part of the song can be started.
class Vocoder
{
public:
    Vocoder(const ShifterInput &x, double ratio, const StretchProfile &profile, double formantPitch, long long start)
        : m_x(x), m_ratio(ratio), m_profile(profile), m_n(windowSize(x.sampleRate(), profile)), m_hop(m_n / Overlap),
          m_half(m_n / 2), m_bins(m_n / 2 + 1), m_formantPitch(formantPitch)
    {
        const int n = m_n, hop = m_hop;
        m_window.resize(n);
        for (int i = 0; i < n; ++i) // periodic Hann
            m_window[i] = float(0.5 - 0.5 * std::cos(TwoPi * i / n));
        // Sum of squared windows at each position within a hop (overlap-add normalisation).
        m_norm.assign(hop, 0.0f);
        for (int i = 0; i < n; ++i)
            m_norm[i % hop] += m_window[i] * m_window[i];
        m_binAdvance.resize(m_bins);
        for (int b = 0; b < m_bins; ++b) // a bin-centred sinusoid's phase gain per hop
            m_binAdvance[b] = TwoPi * b * hop / n;
        m_resetFrom = std::min(m_bins, int(std::ceil(ResetAboveHz * n / x.sampleRate())));
        m_minGap = TransientMinGapS * x.sampleRate();
        m_rise = std::pow(10.0, TransientRiseDb / 20);
        m_pitchedFormants = profile.formant && std::abs(formantPitch - 1) > 1e-6;
        m_centreSlack = hop / (2 * ratio); // half the input distance between frames

        // Synthesis frame k covers stretched samples [(k - Overlap + 1) * hop, (k + 1) * hop);
        // a sample is complete once all Overlap frames covering it are added.
        m_k = start;
        m_validFrom = start * hop; // earlier samples lack frames before `start`
        m_pending.assign(std::size_t(Overlap - 1) * hop * 2, 0.0f);

        m_fft.SetFlag(Eigen::FFT<float>::HalfSpectrum);
        m_frame.resize(n);
        for (auto &s : m_cur)
            s.resize(m_bins);
        for (auto &s : m_prev)
            s.resize(m_bins);
        m_spec.resize(m_bins);
    }

    int hop() const { return m_hop; }
    long long k() const { return m_k; }

    // How many more frames until stretched samples before `end` are complete.
    long long framesFor(long long end) const
    {
        const long long ceilDiv = (end + m_hop - 1) / m_hop;
        return std::max(0LL, ceilDiv + Overlap - 1 - m_k);
    }

    // Run `count` more frames; appends the stretched samples they completed
    // (interleaved stereo), which follow the previously returned ones.
    void process(int count, std::vector<float> &out)
    {
        const int n = m_n, hop = m_hop, half = m_half, bins = m_bins;
        const long long k0 = m_k;
        std::vector<float> acc(std::size_t(count + Overlap - 1) * hop * 2, 0.0f);
        std::copy(m_pending.begin(), m_pending.end(), acc.begin());

        std::vector<float> mag(bins), magPrev(bins);
        std::vector<double> phase(bins), advance(bins), locked(bins), cur(bins);
        std::vector<int> near;
        std::vector<cfloat> rotation(bins);
        std::vector<float> gain;

        for (int j = 0; j < count; ++j) {
            const long long outCentre = (k0 + j) * hop - n + hop + half;
            const long long inCentre = (long long)roundEven(double(outCentre) / m_ratio);
            const long long start = inCentre - half;
            for (int c = 0; c < 2; ++c) {
                analyse(start, c, m_cur[c]);
                analyse(start - hop, c, m_prev[c]);
            }
            for (int b = 0; b < bins; ++b) {
                const cfloat ref = m_cur[0][b] + m_cur[1][b];
                const cfloat refPrev = m_prev[0][b] + m_prev[1][b];
                mag[b] = std::abs(m_cur[0][b]) + std::abs(m_cur[1][b]);
                magPrev[b] = std::abs(m_prev[0][b]) + std::abs(m_prev[1][b]);
                phase[b] = double(std::arg(ref));
                const double dev = phase[b] - double(std::arg(refPrev)) - m_binAdvance[b];
                advance[b] = m_binAdvance[b] + (dev - TwoPi * roundEven(dev / TwoPi));
            }
            nearestPeaks(mag, near);
            for (int b = 0; b < bins; ++b)
                locked[b] = (advance[near[b]] - phase[near[b]]) + phase[b];

            double df = 0;
            if (m_profile.transients) {
                const float peakLevel = *std::max_element(mag.begin(), mag.end());
                int active = 0, rising = 0;
                for (int b = 0; b < bins; ++b) {
                    if (mag[b] + magPrev[b] > peakLevel * 1e-3f) {
                        ++active;
                        rising += mag[b] > magPrev[b] * m_rise;
                    }
                }
                df = double(rising) / std::max(active, 1);
            }

            if (m_synthPhase.empty()) {
                cur = phase;
            } else {
                for (int b = 0; b < bins; ++b)
                    cur[b] = m_synthPhase[near[b]] + locked[b];
            }
            const double pos = double(inCentre);
            if (df > TransientFraction && df > m_prevDf && pos - m_lastOnset >= m_minGap) {
                // The rise shows as soon as the onset enters the window's leading
                // edge (within the last hop): reset the frame centred on it.
                m_lastOnset = pos + half - hop / 2;
                m_resetAt = m_lastOnset - m_centreSlack;
            }
            if (pos >= m_resetAt) {
                for (int b = m_resetFrom; b < bins; ++b)
                    cur[b] = phase[b];
                m_resetAt = std::numeric_limits<double>::infinity();
            }
            m_prevDf = df;
            m_synthPhase = cur;

            for (int b = 0; b < bins; ++b)
                rotation[b] = cfloat(std::polar(1.0, cur[b] - phase[b]));
            if (m_pitchedFormants) {
                formantGain(mag, gain);
                for (int b = 0; b < bins; ++b)
                    rotation[b] *= gain[b];
            }
            // Resynthesise each channel and overlap-add: frame k0 + j starts at j * hop in acc.
            for (int c = 0; c < 2; ++c) {
                for (int b = 0; b < bins; ++b)
                    m_spec[b] = m_cur[c][b] * rotation[b];
                m_fft.inv(m_frame.data(), m_spec.data(), n);
                float *dst = acc.data() + std::size_t(j) * hop * 2 + c;
                for (int i = 0; i < n; ++i)
                    dst[2 * i] += m_frame[i] * m_window[i];
            }
        }

        // acc starts at stretched sample (k0 - Overlap + 1) * hop, a multiple of hop.
        const std::size_t doneFrames = std::size_t(count) * hop;
        m_pending.assign(acc.begin() + std::ptrdiff_t(2 * doneFrames), acc.end());
        m_k = k0 + count;
        const long long skip = std::max(0LL, m_validFrom - (k0 - Overlap + 1) * hop);
        for (std::size_t i = std::size_t(skip); i < doneFrames; ++i) {
            const float norm = m_norm[i % hop];
            out.push_back(acc[2 * i] / norm);
            out.push_back(acc[2 * i + 1] / norm);
        }
    }

private:
    // Windowed input frame of channel c starting at `start` (zeros outside the input) -> spectrum.
    void analyse(long long start, int c, std::vector<cfloat> &spec)
    {
        m_x.read(start, m_n, c, m_frame.data());
        for (int i = 0; i < m_n; ++i)
            m_frame[i] *= m_window[i];
        m_fft.fwd(spec.data(), m_frame.data(), m_n);
    }

    // Gain that moves the envelope of `mag` so that, once the audio is
    // resampled by the pitch ratio (all frequencies scaled by it), the formants
    // end up where they were: at bin f, multiply by E(f * pitch) / E(f).
    void formantGain(const std::vector<float> &mag, std::vector<float> &gain)
    {
        const int n = m_n, bins = m_bins;
        const int lifter = std::max(2, int(m_x.sampleRate() * FormantQuefrencyS));
        // log spectral envelope by cepstral liftering
        for (int b = 0; b < bins; ++b)
            m_spec[b] = cfloat(std::log(mag[b] + 1e-9f), 0.0f);
        std::vector<float> cep(n);
        m_fft.inv(cep.data(), m_spec.data(), n);
        for (int i = lifter; i < n - lifter + 1; ++i)
            cep[i] = 0.0f;
        std::vector<cfloat> envSpec(bins);
        m_fft.fwd(envSpec.data(), cep.data(), n);
        std::vector<double> env(bins);
        for (int b = 0; b < bins; ++b)
            env[b] = envSpec[b].real();

        const double limit = FormantMaxGainDb / 20 * std::log(10.0);
        gain.resize(bins);
        for (int b = 0; b < bins; ++b) {
            const double p = std::min(b * m_formantPitch, double(bins - 1));
            const int i0 = std::min(int(p), bins - 2);
            const double frac = p - i0;
            const double shifted = env[i0] * (1 - frac) + env[i0 + 1] * frac;
            gain[b] = float(std::exp(std::clamp(shifted - env[b], -limit, limit)));
        }
    }

    const ShifterInput &m_x;
    const double m_ratio;
    const StretchProfile m_profile;
    const int m_n, m_hop, m_half, m_bins;
    const double m_formantPitch;
    std::vector<float> m_window, m_norm;
    std::vector<double> m_binAdvance;
    int m_resetFrom = 0;
    double m_minGap = 0, m_rise = 1, m_centreSlack = 0;
    bool m_pitchedFormants = false;

    long long m_k = 0, m_validFrom = 0;
    std::vector<float> m_pending; // incomplete tail (interleaved)
    std::vector<double> m_synthPhase; // last frame's phases (empty: none yet)
    double m_prevDf = 1.0;
    double m_lastOnset = -std::numeric_limits<double>::infinity(); // input position of the last onset
    double m_resetAt = std::numeric_limits<double>::infinity(); // reset the first frame centred at or after this

    Eigen::FFT<float> m_fft;
    std::vector<float> m_frame;
    std::vector<cfloat> m_cur[2], m_prev[2], m_spec;
};

AudioBuffer timeStretch(const AudioBuffer &x, double ratio, const StretchProfile &profile, double formantPitch,
                        const CancelFlag *cancel, const FractionFn &progress)
{
    const long long outLen = (long long)roundEven(double(x.frames()) * ratio);
    AudioBuffer y(std::size_t(outLen), x.sampleRate);
    const BufferInput input(x);
    Vocoder voc(input, ratio, profile, formantPitch, 0);
    const double total = double(std::max(voc.framesFor(outLen), 1LL));
    long long filled = 0;
    std::vector<float> done;
    while (filled < outLen) {
        checkCancel(cancel);
        done.clear();
        voc.process(int(std::min<long long>(BlockFrames, voc.framesFor(outLen))), done);
        const long long take = std::min<long long>((long long)done.size() / 2, outLen - filled);
        std::copy(done.begin(), done.begin() + 2 * take, y.samples.begin() + 2 * filled);
        filled += take;
        if (progress)
            progress(double(voc.k()) / total);
    }
    return y;
}

AudioBuffer shift(const AudioBuffer &x, double semitones, int speed, const StretchProfile &profile,
                  const CancelFlag *cancel, const FractionFn &progress)
{
    const PitchFraction pitch = pitchFraction(semitones);
    const double stretchShare = pitch.isUnity() ? 1.0 : 0.85; // rough share of the work, for progress
    auto stage = [&](double offset, double share) -> FractionFn {
        if (!progress)
            return {};
        return [&progress, offset, share](double f) { progress(offset + share * f); };
    };
    AudioBuffer y = timeStretch(x, 100.0 / speed * pitch.value(), profile, pitch.value(), cancel,
                                stage(0.0, stretchShare));
    if (!pitch.isUnity()) // shorten (higher pitch) or lengthen (lower) back to the target length
        y = resample(y, pitch.den, pitch.num, cancel, stage(stretchShare, 1 - stretchShare));
    y.sampleRate = x.sampleRate;
    return y;
}

// ----- streaming -----------------------------------------------------------------------

StreamShifter::StreamShifter(std::shared_ptr<const AudioBuffer> x, double semitones, int speed,
                             const StretchProfile &profile, long long start)
    : StreamShifter(std::make_shared<const BufferInput>(std::move(x)), semitones, speed, profile, start)
{
}

StreamShifter::StreamShifter(std::shared_ptr<const ShifterInput> x, double semitones, int speed,
                             const StretchProfile &profile, long long start)
    : m_x(std::move(x)), m_pos(start)
{
    const PitchFraction pitch = pitchFraction(semitones);
    if (!pitch.isUnity())
        m_kernel = resampleKernel(pitch.den, pitch.num); // resample by den / num
    const long long first = firstNeeded(start);
    const int hop = windowSize(m_x->sampleRate(), profile) / Overlap;
    const long long k = std::max(0LL, first >= 0 ? first / hop : -((-first + hop - 1) / hop));
    m_voc = std::make_unique<Vocoder>(*m_x, 100.0 / speed * pitch.value(), profile, pitch.value(), k);
    // Stretched samples [bufStart, bufStart + frames); before k * hop they are zeros.
    m_bufStart = std::min(first, k * hop);
    m_buf.assign(std::size_t(k * hop - m_bufStart) * 2, 0.0f);
}

StreamShifter::~StreamShifter() = default;

long long StreamShifter::firstNeeded(long long m) const
{
    if (!m_kernel)
        return m;
    return (m * m_kernel->down) / m_kernel->up - m_kernel->width + 1; // m >= 0
}

void StreamShifter::fill(long long end)
{
    long long have = m_bufStart + (long long)m_buf.size() / 2;
    while (have < end) {
        const std::size_t before = m_buf.size();
        m_voc->process(int(std::max(1LL, std::min<long long>(BlockFrames, m_voc->framesFor(end)))), m_buf);
        have += (long long)(m_buf.size() - before) / 2;
    }
}

void StreamShifter::read(long long n, float *out)
{
    const long long m0 = m_pos, m1 = m_pos + n;
    if (m_kernel) {
        fill(((m1 - 1) * m_kernel->down) / m_kernel->up + m_kernel->width + 1);
        resampleRange(*m_kernel, m_buf.data(), m_bufStart, (long long)m_buf.size() / 2, m0, m1, out);
    } else {
        fill(m1);
        std::copy_n(m_buf.begin() + 2 * (m0 - m_bufStart), 2 * n, out);
    }
    m_pos = m1;
    const long long drop = firstNeeded(m1) - m_bufStart;
    if (drop > 0) {
        m_buf.erase(m_buf.begin(), m_buf.begin() + 2 * drop);
        m_bufStart += drop;
    }
}

std::vector<float> StreamShifter::read(long long n)
{
    std::vector<float> out(std::size_t(2 * n));
    read(n, out.data());
    return out;
}

} // namespace btg
