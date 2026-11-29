#include "beat_this.h"

#include "resample.h"
#include "threadpool.h"
#include "torch_checkpoint.h"

#include <Eigen/Core>
#include <unsupported/Eigen/FFT>
#include <unsupported/Eigen/SpecialFunctions>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <thread>

namespace btg::beat_this {

using Mat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowVec = Eigen::Matrix<float, 1, Eigen::Dynamic>;

// ----- spectrogram ---------------------------------------------------------------

namespace {

constexpr int NFft = 1024;
constexpr int Hop = 441;
constexpr int Bins = NFft / 2 + 1;

double hzToMel(double f) // slaney
{
    constexpr double fSp = 200.0 / 3, minLogHz = 1000.0, minLogMel = minLogHz / fSp;
    const double logStep = std::log(6.4) / 27.0;
    return f >= minLogHz ? minLogMel + std::log(f / minLogHz) / logStep : f / fSp;
}

double melToHz(double m)
{
    constexpr double fSp = 200.0 / 3, minLogHz = 1000.0, minLogMel = minLogHz / fSp;
    const double logStep = std::log(6.4) / 27.0;
    return m >= minLogMel ? minLogHz * std::exp(logStep * (m - minLogMel)) : fSp * m;
}

// torchaudio.functional.melscale_fbanks(513, 30, 11000, 128, 22050, norm=None,
// mel_scale="slaney"): Bins x MelBands.
const Mat &melFilterbank()
{
    static const Mat fb = [] {
        Mat m(Bins, MelBands);
        const double mMin = hzToMel(30.0), mMax = hzToMel(11000.0);
        std::vector<double> fPts(MelBands + 2);
        for (int i = 0; i < MelBands + 2; ++i)
            fPts[std::size_t(i)] = melToHz(mMin + (mMax - mMin) * i / (MelBands + 1));
        for (int b = 0; b < Bins; ++b) {
            const double f = SampleRate / 2.0 * b / (Bins - 1);
            for (int j = 0; j < MelBands; ++j) {
                const double down = (f - fPts[std::size_t(j)]) / (fPts[std::size_t(j) + 1] - fPts[std::size_t(j)]);
                const double up = (fPts[std::size_t(j) + 2] - f) / (fPts[std::size_t(j) + 2] - fPts[std::size_t(j) + 1]);
                m(b, j) = float(std::max(0.0, std::min(down, up)));
            }
        }
        return m;
    }();
    return fb;
}

} // namespace

std::vector<float> spectrogram(const std::vector<float> &x, int *framesOut)
{
    const long long n = (long long)x.size();
    if (n <= NFft / 2)
        throw Error(QStringLiteral("The audio is too short for beat detection."));
    const int frames = int(1 + n / Hop);
    if (framesOut)
        *framesOut = frames;
    // centered frames, reflect padding (without repeating the edge sample)
    auto at = [&](long long i) {
        i -= NFft / 2;
        if (i < 0)
            i = -i;
        if (i >= n)
            i = 2 * (n - 1) - i;
        return x[std::size_t(i)];
    };
    std::vector<float> window(NFft);
    for (int i = 0; i < NFft; ++i) // periodic Hann
        window[std::size_t(i)] = float(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / NFft));
    const Mat &fb = melFilterbank();
    std::vector<float> out(std::size_t(frames) * MelBands);
    const float norm = 1.0f / std::sqrt(float(NFft)); // normalized="frame_length"

    const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 8);
    std::vector<std::thread> workers;
    for (int w = 0; w < threads; ++w)
        workers.emplace_back([&, w] {
            Eigen::FFT<float> fft;
            std::vector<float> frame(NFft);
            std::vector<std::complex<float>> spec;
            RowVec mag(Bins);
            for (int f = w; f < frames; f += threads) {
                const long long start = (long long)f * Hop;
                for (int i = 0; i < NFft; ++i)
                    frame[std::size_t(i)] = at(start + i) * window[std::size_t(i)];
                fft.fwd(spec, frame);
                for (int b = 0; b < Bins; ++b)
                    mag[b] = std::abs(spec[std::size_t(b)]) * norm;
                Eigen::Map<RowVec> mel(out.data() + std::size_t(f) * MelBands, MelBands);
                mel.noalias() = mag * fb;
                mel = (mel.array() * 1000.0f).log1p();
            }
        });
    for (auto &t : workers)
        t.join();
    return out;
}

std::vector<float> monoSignal(const AudioBuffer &audio, const CancelFlag *cancel)
{
    // beat_this resamples with soxr (quality "HQ"): this filter has about the
    // same response (-3.5 dB at 0.952 of the Nyquist, < -120 dB beyond it),
    // which matters for the top mel bands (up to 11 kHz).
    const ResampleSpec soxrLike{0.957, 100, 12.5};
    AudioBuffer r;
    if (audio.sampleRate == SampleRate) {
        r = audio;
    } else { // the long filter: in parallel
        const auto k = resampleKernel(SampleRate, audio.sampleRate, soxrLike);
        const long long length = (long long)audio.frames();
        const long long outLen = (length * k->up + k->down - 1) / k->down;
        r = AudioBuffer(std::size_t(outLen), SampleRate);
        const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
        const long long step = (outLen + threads - 1) / threads;
        std::vector<std::thread> workers;
        for (long long m0 = 0; m0 < outLen; m0 += step)
            workers.emplace_back([&, m0] {
                constexpr long long Block = 1 << 15;
                for (long long a = m0; a < std::min(outLen, m0 + step); a += Block) {
                    if (cancel && cancel->load(std::memory_order_relaxed))
                        return;
                    const long long b = std::min({outLen, m0 + step, a + Block});
                    resampleRange(*k, audio.samples.data(), 0, length, a, b, r.samples.data() + 2 * a);
                }
            });
        for (auto &t : workers)
            t.join();
        checkCancel(cancel);
    }
    std::vector<float> mono(r.frames());
    for (std::size_t i = 0; i < mono.size(); ++i)
        mono[i] = 0.5f * (r.samples[2 * i] + r.samples[2 * i + 1]);
    return mono;
}

// ----- the network ----------------------------------------------------------------------------

namespace {

constexpr int HeadDim = 32;
constexpr float NormEps = 1e-12f; // F.normalize
constexpr float BnEps = 1e-5f;

struct Linear
{
    Mat wt; // in x out (the transposed torch weight)
    RowVec b; // empty: no bias
    void apply(const Mat &x, Mat &y) const
    {
        y.noalias() = x * wt;
        if (b.size())
            y.rowwise() += b;
    }
};

struct Attention
{
    RowVec norm;
    Linear qkv, gates, out;
    int heads = 0;
};

struct FeedForward
{
    RowVec norm;
    Linear in, out;
};

// Eval-mode batch norm, folded: y = x * scale + shift.
struct BatchNorm
{
    RowVec scale, shift;
};

// Conv2d over (frequency, time), kernel (kh, 3), stride (kh, 1), padding (0, 1), no bias.
struct Conv
{
    Mat w; // (kh * 3 * cin) x cout, rows ordered (kf, kt, ci)
    int kh = 0, cin = 0, cout = 0;
};

struct FrontendBlock
{
    Attention attnF, attnT;
    FeedForward ffF, ffT;
    Conv conv;
    BatchNorm norm;
};

// Activations of the frontend: frequency x time x channel, as a (F*T) x C matrix
// (row f*T + t). Attention sequences run along f (rows t, T+t, ...) or along t.
struct Grid
{
    int f = 0, t = 0;
    Mat x;
};

void gelu(Mat &x)
{
    auto a = x.array();
    a = 0.5f * a * (1.0f + (a * float(1.0 / std::numbers::sqrt2)).erf());
}

// RMSNorm as beat_this: F.normalize(x) * sqrt(dim) * gamma.
void rmsNorm(const Mat &x, const RowVec &gamma, Mat &y)
{
    const float scale = std::sqrt(float(x.cols()));
    y.resize(x.rows(), x.cols());
    for (Eigen::Index r = 0; r < x.rows(); ++r) {
        const float n = std::max(x.row(r).norm(), NormEps);
        y.row(r) = x.row(r).cwiseProduct(gamma) * (scale / n);
    }
}

} // namespace

struct Model::Weights
{
    BatchNorm bn1d;
    Conv stem;
    BatchNorm bn2d;
    FrontendBlock blocks[3];
    Linear linear; // rows reordered to (f, c) inputs
    struct Layer
    {
        Attention attn;
        FeedForward ff;
    };
    std::vector<Layer> layers;
    RowVec finalNorm;
    Linear head;
    // rotary embedding: cos/sin per position (rows) and frequency pair
    Mat cosTable, sinTable;

    void attention(const Attention &a, const Mat &x, int sequences, int length, Eigen::Index seqStep,
                   Eigen::Index posStep, Mat &result) const;
    void feedForward(const FeedForward &ff, Mat &x) const; // x += ff(x)
    void conv(const Conv &c, const Grid &in, Grid &out) const;
};

namespace {

using TensorMap = std::map<std::string, TorchCheckpoint::Tensor>;

const TorchCheckpoint::Tensor *tensor(const TensorMap &t, const std::string &name,
                                      std::initializer_list<std::int64_t> shape)
{
    const auto it = t.find("model." + name);
    if (it == t.end())
        throw CheckpointError(QStringLiteral("The beat model has no tensor %1.").arg(QString::fromStdString(name)));
    if (!std::equal(it->second.shape.begin(), it->second.shape.end(), shape.begin(), shape.end()))
        throw CheckpointError(QStringLiteral("Unexpected shape for %1.").arg(QString::fromStdString(name)));
    return &it->second;
}

RowVec vec(const TensorMap &t, const std::string &name, int n)
{
    const auto &v = *tensor(t, name, {n});
    return Eigen::Map<const RowVec>(v.data.data(), n);
}

Linear linear(const TensorMap &t, const std::string &name, int in, int out, bool bias)
{
    const auto &w = *tensor(t, name + ".weight", {out, in});
    Linear l;
    l.wt = Eigen::Map<const Mat>(w.data.data(), out, in).transpose();
    if (bias)
        l.b = vec(t, name + ".bias", out);
    return l;
}

BatchNorm batchNorm(const TensorMap &t, const std::string &name, int n)
{
    const RowVec w = vec(t, name + ".weight", n), b = vec(t, name + ".bias", n);
    const RowVec mean = vec(t, name + ".running_mean", n), var = vec(t, name + ".running_var", n);
    BatchNorm bn;
    bn.scale = w.array() / (var.array() + BnEps).sqrt();
    bn.shift = b.array() - mean.array() * bn.scale.array();
    return bn;
}

Attention attention(const TensorMap &t, const std::string &name, int dim, std::vector<float> *freqs)
{
    Attention a;
    a.heads = dim / HeadDim;
    a.norm = vec(t, name + ".norm.gamma", dim);
    a.qkv = linear(t, name + ".to_qkv", dim, 3 * dim, false);
    a.gates = linear(t, name + ".to_gates", dim, a.heads, true);
    a.out = linear(t, name + ".to_out.0", dim, dim, false);
    // One rotary embedding is shared by every attention layer.
    const auto &f = *tensor(t, name + ".rotary_embed.freqs", {HeadDim / 2});
    if (freqs->empty())
        *freqs = f.data;
    else if (*freqs != f.data)
        throw CheckpointError(QStringLiteral("Unexpected rotary embedding in the beat model."));
    return a;
}

FeedForward feedForward(const TensorMap &t, const std::string &name, int dim)
{
    FeedForward ff;
    ff.norm = vec(t, name + ".net.0.gamma", dim);
    ff.in = linear(t, name + ".net.1", dim, 4 * dim, true);
    ff.out = linear(t, name + ".net.4", 4 * dim, dim, true);
    return ff;
}

Conv conv(const TensorMap &t, const std::string &name, int cin, int cout, int kh)
{
    const auto &w = *tensor(t, name, {cout, cin, kh, 3});
    Conv c;
    c.kh = kh;
    c.cin = cin;
    c.cout = cout;
    c.w.resize(kh * 3 * cin, cout);
    for (int co = 0; co < cout; ++co)
        for (int ci = 0; ci < cin; ++ci)
            for (int kf = 0; kf < kh; ++kf)
                for (int kt = 0; kt < 3; ++kt)
                    c.w((kf * 3 + kt) * cin + ci, co) = w.data[std::size_t(((co * cin + ci) * kh + kf) * 3 + kt)];
    return c;
}

void bnGelu(Mat &x, const BatchNorm &bn)
{
    x.array().rowwise() *= bn.scale.array();
    x.rowwise() += bn.shift;
    gelu(x);
}

} // namespace

Model::Model(const QString &checkpointPath) : m(std::make_unique<Weights>())
{
    const TorchCheckpoint ckpt(checkpointPath);
    const TensorMap t = ckpt.tensors("state_dict");
    std::vector<float> freqs;

    m->bn1d = batchNorm(t, "frontend.stem.bn1d", MelBands);
    m->stem = conv(t, "frontend.stem.conv2d.weight", 1, 32, 4);
    m->bn2d = batchNorm(t, "frontend.stem.bn2d", 32);
    int dim = 32;
    for (int i = 0; i < 3; ++i, dim *= 2) {
        const std::string p = "frontend.blocks." + std::to_string(i);
        FrontendBlock &b = m->blocks[i];
        b.attnF = attention(t, p + ".partial.attnF", dim, &freqs);
        b.ffF = feedForward(t, p + ".partial.ffF", dim);
        b.attnT = attention(t, p + ".partial.attnT", dim, &freqs);
        b.ffT = feedForward(t, p + ".partial.ffT", dim);
        b.conv = conv(t, p + ".conv2d.weight", dim, 2 * dim, 2);
        b.norm = batchNorm(t, p + ".norm", 2 * dim);
    }
    // frontend output: 256 channels x 4 frequencies, flattened as (c f) by
    // beat_this; our rows are (f c).
    const Linear lin = linear(t, "frontend.linear", 1024, 512, true);
    m->linear.b = lin.b;
    m->linear.wt.resize(1024, 512);
    for (int c = 0; c < 256; ++c)
        for (int f = 0; f < 4; ++f)
            m->linear.wt.row(f * 256 + c) = lin.wt.row(c * 4 + f);
    for (int i = 0;; ++i) {
        const std::string p = "transformer_blocks.layers." + std::to_string(i);
        if (!t.count("model." + p + ".0.norm.gamma"))
            break;
        m->layers.push_back({attention(t, p + ".0", 512, &freqs), feedForward(t, p + ".1", 512)});
    }
    if (m->layers.size() != 6)
        throw CheckpointError(QStringLiteral("Unexpected beat model layout."));
    m->finalNorm = vec(t, "transformer_blocks.norm.gamma", 512);
    m->head = linear(t, "task_heads.beat_downbeat_lin", 512, 2, true);

    // rotary angles, computed in float like rotary-embedding-torch
    m->cosTable.resize(ChunkFrames, HeadDim / 2);
    m->sinTable.resize(ChunkFrames, HeadDim / 2);
    for (int p = 0; p < ChunkFrames; ++p)
        for (int i = 0; i < HeadDim / 2; ++i) {
            const float a = float(p) * freqs[std::size_t(i)];
            m->cosTable(p, i) = std::cos(a);
            m->sinTable(p, i) = std::sin(a);
        }
}

Model::~Model() = default;

// Self-attention of the rows of x (already the residual stream), grouped in
// `sequences` sequences of `length` tokens: token j of sequence s is row
// s * seqStep + j * posStep. result = attention output (without the residual).
void Model::Weights::attention(const Attention &a, const Mat &x, int sequences, int length, Eigen::Index seqStep,
                               Eigen::Index posStep, Mat &result) const
{
    const Eigen::Index dim = x.cols();
    Mat xn, qkv, gates;
    rmsNorm(x, a.norm, xn);
    a.qkv.apply(xn, qkv);
    a.gates.apply(xn, gates);
    gates = (1.0f + (-gates.array()).exp()).inverse();

    Mat heads(x.rows(), dim);
    Mat q(length, HeadDim), k(length, HeadDim), v(length, HeadDim), s(length, length), o(length, HeadDim);
    const float scale = 1.0f / std::sqrt(float(HeadDim));
    auto rotate = [&](Mat &m) { // interleaved pairs (x0, x1) -> (x0 cos - x1 sin, x1 cos + x0 sin)
        for (int j = 0; j < length; ++j)
            for (int i = 0; i < HeadDim / 2; ++i) {
                const float c = cosTable(j, i), sn = sinTable(j, i);
                const float x0 = m(j, 2 * i), x1 = m(j, 2 * i + 1);
                m(j, 2 * i) = x0 * c - x1 * sn;
                m(j, 2 * i + 1) = x1 * c + x0 * sn;
            }
    };
    for (int seq = 0; seq < sequences; ++seq)
        for (int h = 0; h < a.heads; ++h) {
            for (int j = 0; j < length; ++j) {
                const Eigen::Index r = seq * seqStep + j * posStep;
                q.row(j) = qkv.block(r, h * HeadDim, 1, HeadDim);
                k.row(j) = qkv.block(r, dim + h * HeadDim, 1, HeadDim);
                v.row(j) = qkv.block(r, 2 * dim + h * HeadDim, 1, HeadDim);
            }
            rotate(q);
            rotate(k);
            s.noalias() = (q * scale) * k.transpose();
            for (int j = 0; j < length; ++j) {
                auto row = s.row(j).array();
                row = (row - row.maxCoeff()).exp();
                row /= row.sum();
            }
            o.noalias() = s * v;
            for (int j = 0; j < length; ++j) {
                const Eigen::Index r = seq * seqStep + j * posStep;
                heads.block(r, h * HeadDim, 1, HeadDim) = o.row(j) * gates(r, h);
            }
        }
    a.out.apply(heads, result);
}

void Model::Weights::feedForward(const FeedForward &ff, Mat &x) const
{
    Mat xn, hidden, y;
    rmsNorm(x, ff.norm, xn);
    ff.in.apply(xn, hidden);
    gelu(hidden);
    ff.out.apply(hidden, y);
    x += y;
}

void Model::Weights::conv(const Conv &c, const Grid &in, Grid &out) const
{
    out.f = in.f / c.kh;
    out.t = in.t;
    out.x.resize(Eigen::Index(out.f) * out.t, c.cout);
    const int t = in.t, cin = c.cin;
    Mat patches(t, c.kh * 3 * cin);
    for (int fo = 0; fo < out.f; ++fo) {
        patches.setZero();
        for (int kf = 0; kf < c.kh; ++kf) {
            const Eigen::Index base = Eigen::Index(fo * c.kh + kf) * t;
            for (int kt = 0; kt < 3; ++kt) {
                const int col = (kf * 3 + kt) * cin;
                const int t0 = std::max(0, 1 - kt), t1 = std::min(t, t + 1 - kt); // source t + kt - 1 in range
                for (int ti = t0; ti < t1; ++ti)
                    patches.block(ti, col, 1, cin) = in.x.row(base + ti + kt - 1);
            }
        }
        out.x.middleRows(Eigen::Index(fo) * t, t).noalias() = patches * c.w;
    }
}

Logits Model::predictChunk(const float *spect, int frames, const Probe &probe, const CancelFlag *cancel) const
{
    const Weights &w = *m;
    auto dump = [&](const char *name, const Mat &x) {
        if (probe)
            probe(name, x.data(), std::size_t(x.size()));
    };
    const int t = frames;

    // stem: batch norm per mel band, conv to 32 channels x 32 frequencies
    Grid g;
    g.f = MelBands;
    g.t = t;
    g.x.resize(Eigen::Index(MelBands) * t, 1);
    for (int f = 0; f < MelBands; ++f)
        for (int i = 0; i < t; ++i)
            g.x(Eigen::Index(f) * t + i, 0) = spect[std::size_t(i) * MelBands + std::size_t(f)] * w.bn1d.scale[f] + w.bn1d.shift[f];
    Grid h;
    w.conv(w.stem, g, h);
    bnGelu(h.x, w.bn2d);
    dump("stem", h.x);

    static const char *blockNames[] = {"block0", "block1", "block2"};
    Mat a;
    for (int i = 0; i < 3; ++i) {
        checkCancel(cancel);
        const FrontendBlock &b = w.blocks[i];
        // across frequencies (a sequence per frame), then across time (one per frequency)
        w.attention(b.attnF, h.x, h.t, h.f, 1, h.t, a);
        h.x += a;
        w.feedForward(b.ffF, h.x);
        w.attention(b.attnT, h.x, h.f, h.t, h.t, 1, a);
        h.x += a;
        w.feedForward(b.ffT, h.x);
        w.conv(b.conv, h, g);
        bnGelu(g.x, b.norm);
        std::swap(g, h);
        dump(blockNames[i], h.x);
    }

    // (f, t, c) -> t x (f c)
    Mat flat(t, h.f * h.x.cols());
    for (int f = 0; f < h.f; ++f)
        flat.middleCols(f * h.x.cols(), h.x.cols()) = h.x.middleRows(Eigen::Index(f) * t, t);
    Mat x;
    w.linear.apply(flat, x);
    dump("frontend", x);

    for (const auto &layer : w.layers) {
        checkCancel(cancel);
        w.attention(layer.attn, x, 1, t, 0, 1, a);
        x += a;
        w.feedForward(layer.ff, x);
    }
    Mat xn;
    rmsNorm(x, w.finalNorm, xn);
    dump("transformer", xn);
    Mat out;
    w.head.apply(xn, out);

    Logits l;
    l.beat.resize(std::size_t(t));
    l.downbeat.resize(std::size_t(t));
    for (int i = 0; i < t; ++i) {
        l.downbeat[std::size_t(i)] = out(i, 1);
        l.beat[std::size_t(i)] = out(i, 0) + out(i, 1); // SumHead
    }
    return l;
}

std::vector<int> chunkStarts(int n)
{
    constexpr int step = ChunkFrames - 2 * BorderFrames;
    std::vector<int> starts;
    for (int s = -BorderFrames; s < n - BorderFrames; s += step)
        starts.push_back(s);
    if (n > step)
        starts.back() = n - (ChunkFrames - BorderFrames);
    return starts;
}

Logits Model::predict(const std::vector<float> &spect, int threads, const CancelFlag *cancel,
                      const std::function<void(double)> &progress) const
{
    const int n = int(spect.size() / MelBands);
    const std::vector<int> starts = chunkStarts(n);
    if (threads <= 0)
        threads = std::max(1, int(std::thread::hardware_concurrency()) / 2);
    threads = std::min<int>(threads, int(starts.size()));

    std::vector<Logits> results(starts.size());
    std::atomic<int> done{0};
    {
        ThreadPool pool(threads);
        std::vector<std::future<void>> jobs;
        for (std::size_t c = 0; c < starts.size(); ++c)
            jobs.push_back(pool.submit([&, c] {
                if (cancel && cancel->load(std::memory_order_relaxed))
                    return;
                const int s = starts[c];
                const int lo = std::max(s, 0), hi = std::min(s + ChunkFrames, n);
                const int left = std::max(0, -s), right = std::max(0, std::min(BorderFrames, s + ChunkFrames - n));
                const int len = left + (hi - lo) + right;
                std::vector<float> chunk(std::size_t(len) * MelBands, 0.0f);
                std::copy(spect.begin() + std::ptrdiff_t(lo) * MelBands, spect.begin() + std::ptrdiff_t(hi) * MelBands,
                          chunk.begin() + std::ptrdiff_t(left) * MelBands);
                try {
                    results[c] = predictChunk(chunk.data(), len, {}, cancel);
                } catch (const Cancelled &) {
                    return; // reported below
                }
                const int d = ++done;
                if (progress)
                    progress(double(d) / double(starts.size()));
            }));
        for (auto &j : jobs)
            j.get();
    }
    checkCancel(cancel);

    // Each chunk's prediction without its borders; earlier chunks win where they overlap.
    Logits out;
    out.beat.assign(std::size_t(n), -1000.0f);
    out.downbeat.assign(std::size_t(n), -1000.0f);
    for (std::size_t c = starts.size(); c-- > 0;) {
        const Logits &r = results[c];
        const int count = int(r.beat.size()) - 2 * BorderFrames;
        for (int i = 0; i < count; ++i) {
            const int dst = starts[c] + BorderFrames + i;
            if (dst < 0 || dst >= n)
                continue;
            out.beat[std::size_t(dst)] = r.beat[std::size_t(i + BorderFrames)];
            out.downbeat[std::size_t(dst)] = r.downbeat[std::size_t(i + BorderFrames)];
        }
    }
    return out;
}

// ----- postprocessing ---------------------------------------------------------------------------------

namespace {

// Frames that are the maximum within +/- 3 frames and above logit 0.
std::vector<int> peaks(const std::vector<float> &l)
{
    const int n = int(l.size());
    std::vector<int> out;
    for (int i = 0; i < n; ++i) {
        if (!(l[std::size_t(i)] > 0.0f))
            continue;
        float mx = l[std::size_t(i)];
        for (int j = std::max(0, i - 3); j <= std::min(n - 1, i + 3); ++j)
            mx = std::max(mx, l[std::size_t(j)]);
        if (l[std::size_t(i)] == mx)
            out.push_back(i);
    }
    return out;
}

// beat_this' deduplicate_peaks(width=1): runs of peaks each within 1 frame of
// the running mean are replaced by their mean.
std::vector<double> deduplicate(const std::vector<int> &peaks)
{
    std::vector<double> out;
    if (peaks.empty())
        return out;
    double p = peaks[0];
    int c = 1;
    for (std::size_t i = 1; i < peaks.size(); ++i) {
        const double p2 = peaks[i];
        if (p2 - p <= 1) {
            ++c;
            p += (p2 - p) / c;
        } else {
            out.push_back(p);
            p = p2;
            c = 1;
        }
    }
    out.push_back(p);
    return out;
}

} // namespace

void pickPeaks(const Logits &logits, std::vector<double> *beatsOut, std::vector<double> *downbeatsOut)
{
    std::vector<double> beats = deduplicate(peaks(logits.beat));
    std::vector<double> downbeats = deduplicate(peaks(logits.downbeat));
    for (double &b : beats)
        b /= Fps;
    for (double &d : downbeats) {
        d /= Fps;
        if (beats.empty())
            continue;
        std::size_t best = 0;
        for (std::size_t i = 1; i < beats.size(); ++i)
            if (std::abs(beats[i] - d) < std::abs(beats[best] - d))
                best = i;
        d = beats[best];
    }
    std::sort(downbeats.begin(), downbeats.end());
    downbeats.erase(std::unique(downbeats.begin(), downbeats.end()), downbeats.end());
    *beatsOut = std::move(beats);
    *downbeatsOut = std::move(downbeats);
}

} // namespace btg::beat_this
