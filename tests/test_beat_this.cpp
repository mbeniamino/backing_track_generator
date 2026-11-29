// The beat_this port: the checkpoint reader, the spectrogram, and (with the
// real checkpoint: $BTG_BEAT_MODEL or an installed copy) the network, against
// reference output of the Python implementation (data/make_beat_reference.py).

#include "audio_io.h"
#include "beat_this.h"
#include "beats.h"
#include "model_files.h"
#include "resample.h"
#include "torch_checkpoint.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QTest>

#include <algorithm>
#include <cmath>

using namespace btg;

namespace {

QString data(const char *name)
{
    return QStringLiteral(BTG_TEST_DATA_DIR "/") + QLatin1String(name);
}

QJsonObject reference()
{
    QFile f(data("beat_reference.json"));
    if (!f.open(QIODevice::ReadOnly))
        qFatal("no reference data");
    return QJsonDocument::fromJson(f.readAll()).object();
}

std::vector<float> floats(const QJsonValue &v)
{
    std::vector<float> out;
    for (const QJsonValue &x : v.toArray())
        out.push_back(float(x.toDouble()));
    return out;
}

float maxDiff(const float *a, const std::vector<float> &b)
{
    float m = 0;
    for (std::size_t i = 0; i < b.size(); ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

using Ckpt = TorchCheckpoint;

} // namespace

class TestBeatThis : public QObject
{
    Q_OBJECT

    // The real checkpoint, if there is one.
    QString checkpoint() const
    {
        const QString env = qEnvironmentVariable("BTG_BEAT_MODEL");
        return env.isEmpty() ? findBeatModel() : env;
    }

private Q_SLOTS:
    void checkpointReader()
    {
        const Ckpt c(data("tiny.ckpt"));
        const auto t = c.tensors();
        QCOMPARE(t.size(), std::size_t(5));
        const auto &a = t.at("model.a");
        QCOMPARE(a.shape, (std::vector<std::int64_t>{2, 3}));
        QCOMPARE(a.data, (std::vector<float>{1.5f, -2.0f, 3.25f, 0.0f, 1e-3f, -7.0f}));
        // base = arange(24).reshape(4, 6) / 4: view = base.t(), slice = base[1:3, 2:5]
        const auto &view = t.at("model.view");
        QCOMPARE(view.shape, (std::vector<std::int64_t>{6, 4}));
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 4; ++j)
                QCOMPARE(view.data[std::size_t(i * 4 + j)], float(j * 6 + i) / 4);
        const auto &slice = t.at("model.slice");
        QCOMPARE(slice.shape, (std::vector<std::int64_t>{2, 3}));
        QCOMPARE(slice.data, (std::vector<float>{8 / 4.f, 9 / 4.f, 10 / 4.f, 14 / 4.f, 15 / 4.f, 16 / 4.f}));
        QCOMPARE(t.at("model.scalar").shape, std::vector<std::int64_t>{});
        QCOMPARE(t.at("model.scalar").data, std::vector<float>{42.0f});
        QCOMPARE(t.at("model.count").data, std::vector<float>{7.0f}); // int64
        // other values
        QCOMPARE(std::get<std::int64_t>(Ckpt::item(c.root(), "epoch")->v), std::int64_t(3));
        const auto hp = Ckpt::item(c.root(), "hyper_parameters");
        QCOMPARE(std::get<std::int64_t>(Ckpt::item(hp, "dim")->v), std::int64_t(512));
        QCOMPARE(std::get<double>(Ckpt::item(hp, "rate")->v), 0.5);
        QCOMPARE(std::get<std::string>(Ckpt::item(hp, "name")->v), std::string("x"));
        const auto &flags = std::get<Ckpt::List>(Ckpt::item(hp, "flags")->v);
        QVERIFY(flags.size() == 2 && std::get<bool>(flags[0]->v) &&
                std::holds_alternative<std::monostate>(flags[1]->v));
        QVERIFY(!Ckpt::item(c.root(), "missing"));
    }

    void checkpointErrors()
    {
        QTemporaryDir tmp;
        QVERIFY_THROWS_EXCEPTION(CheckpointError, Ckpt(tmp.filePath(QStringLiteral("none.ckpt"))));
        QFile src(data("tiny.ckpt"));
        QVERIFY(src.open(QIODevice::ReadOnly));
        const QByteArray bytes = src.readAll();
        auto write = [&](const char *name, const QByteArray &content) {
            QFile f(tmp.filePath(QLatin1String(name)));
            if (!f.open(QIODevice::WriteOnly))
                qFatal("cannot write");
            f.write(content);
            return f.fileName();
        };
        QVERIFY_THROWS_EXCEPTION(CheckpointError, Ckpt(write("text.ckpt", "not a checkpoint at all, no zip in here")));
        QVERIFY_THROWS_EXCEPTION(CheckpointError, Ckpt(write("half.ckpt", bytes.left(bytes.size() / 2))));
        QVERIFY_THROWS_EXCEPTION(CheckpointError, Ckpt(write("empty.ckpt", {})));
        // a corrupt pickle: every byte of it flipped in turn must give an error or a value, never a crash
        const qsizetype pkl = bytes.indexOf(QByteArray("\x80\x02", 2)); // the pickle's PROTO opcode
        QVERIFY(pkl > 0);
        for (qsizetype i = pkl; i < std::min<qsizetype>(pkl + 400, bytes.size()); ++i) {
            QByteArray b = bytes;
            b[i] = char(b[i] ^ 0x5a);
            try {
                const Ckpt c(write("flip.ckpt", b));
                (void)c.tensors();
            } catch (const Error &) {
            }
        }
        // not a beat model
        QVERIFY_THROWS_EXCEPTION(CheckpointError, beat_this::Model(data("tiny.ckpt")));
    }

    void spectrogram()
    {
        const QJsonObject ref = reference();
        const AudioBuffer audio = loadAudio(data("beat_input.flac"));
        QCOMPARE(audio.sampleRate, beat_this::SampleRate); // no resampling: same samples as Python
        int frames = 0;
        const std::vector<float> spect = beat_this::spectrogram(beat_this::monoSignal(audio), &frames);
        QCOMPARE(frames, ref.value(QLatin1String("frames")).toInt());
        QCOMPARE(spect.size(), std::size_t(frames) * beat_this::MelBands);
        const QJsonObject frameRef = ref.value(QLatin1String("spect")).toObject();
        QCOMPARE(frameRef.size(), 6);
        for (auto it = frameRef.begin(); it != frameRef.end(); ++it) {
            const float d = maxDiff(spect.data() + it.key().toInt() * beat_this::MelBands, floats(it.value()));
            QVERIFY2(d < 1e-4f, qPrintable(QStringLiteral("frame %1: %2").arg(it.key()).arg(d)));
        }
        QVERIFY_THROWS_EXCEPTION(Error, beat_this::spectrogram(std::vector<float>(400)));
    }

    void network()
    {
        const QString ckpt = checkpoint();
        if (ckpt.isEmpty())
            QSKIP("no beat_this checkpoint (set BTG_BEAT_MODEL)");
        const QJsonObject ref = reference();
        const beat_this::Model model(ckpt);
        const AudioBuffer audio = loadAudio(data("beat_input.flac"));
        const std::vector<float> spect = beat_this::spectrogram(beat_this::monoSignal(audio));
        const beat_this::Logits l = model.predict(spect);
        const float db = maxDiff(l.beat.data(), floats(ref.value(QLatin1String("beat_logits"))));
        const float dd = maxDiff(l.downbeat.data(), floats(ref.value(QLatin1String("downbeat_logits"))));
        QVERIFY2(db < 1e-3f && dd < 1e-3f, qPrintable(QStringLiteral("%1 %2").arg(db).arg(dd)));
        std::vector<double> beats, downbeats;
        beat_this::pickPeaks(l, &beats, &downbeats);
        auto same = [](const std::vector<double> &a, const QJsonValue &b) {
            const QJsonArray r = b.toArray();
            if (a.size() != std::size_t(r.size()))
                return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (std::abs(a[i] - r[qsizetype(i)].toDouble()) > 1e-6)
                    return false;
            return true;
        };
        QVERIFY(same(beats, ref.value(QLatin1String("beats"))));
        QVERIFY(same(downbeats, ref.value(QLatin1String("downbeats"))));

        // The whole detection (from a 44.1 kHz mix, as the app does it).
        const AudioBuffer mix = resampleTo(audio, 44100);
        const BeatGrid g = detectBeats(mix, ckpt);
        QVERIFY(std::abs(g.tempoAt(6.0) - 125) < 1);
        QCOMPARE(g.beatsPerBarAt(6.0), 4);
        CancelFlag cancel{true};
        QVERIFY_THROWS_EXCEPTION(Cancelled, detectBeats(mix, ckpt, {}, &cancel));
        QVERIFY_THROWS_EXCEPTION(BeatError, detectBeats(mix, data("tiny.ckpt")));
    }

    // Long spectrograms: overlapping chunks, the earlier chunk wins (beat_this' "keep_first").
    void chunkMerging()
    {
        const QString ckpt = checkpoint();
        if (ckpt.isEmpty())
            QSKIP("no beat_this checkpoint (set BTG_BEAT_MODEL)");
        const beat_this::Model model(ckpt);
        const AudioBuffer audio = loadAudio(data("beat_input.flac"));
        const std::vector<float> one = beat_this::spectrogram(beat_this::monoSignal(audio));
        std::vector<float> spect;
        for (int i = 0; i < 3; ++i)
            spect.insert(spect.end(), one.begin(), one.end());
        const int n = int(spect.size() / beat_this::MelBands); // 1803 frames: chunks at -6 and 309 (ending at the end)
        QCOMPARE(beat_this::chunkStarts(n), (std::vector<int>{-6, 309}));
        const beat_this::Logits all = model.predict(spect, 2);
        QCOMPARE(all.beat.size(), std::size_t(n));
        auto chunk = [&](int start) {
            std::vector<float> c(std::size_t(beat_this::ChunkFrames) * beat_this::MelBands, 0.0f);
            for (int i = 0; i < beat_this::ChunkFrames; ++i)
                if (start + i >= 0 && start + i < n)
                    std::copy_n(spect.begin() + std::ptrdiff_t(start + i) * beat_this::MelBands, beat_this::MelBands,
                                c.begin() + std::ptrdiff_t(i) * beat_this::MelBands);
            const int len = std::min(beat_this::ChunkFrames, n + beat_this::BorderFrames - start);
            return model.predictChunk(c.data(), len);
        };
        const beat_this::Logits first = chunk(-6), second = chunk(309);
        for (int f : {0, 700, 1487}) // the first chunk's frames 6..1493
            QCOMPARE(all.beat[std::size_t(f)], first.beat[std::size_t(f + 6)]);
        for (int f : {1488, 1600, 1802}) // the rest from the second
            QCOMPARE(all.downbeat[std::size_t(f)], second.downbeat[std::size_t(f - 309)]);
    }

};

QTEST_GUILESS_MAIN(TestBeatThis)
#include "test_beat_this.moc"
