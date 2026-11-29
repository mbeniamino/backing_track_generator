// btg-beats: beat detection from the command line (testing, benchmarks).
//
//   btg-beats [--checkpoint FILE] [--threads N] [--dump DIR] [--spect FILE] INPUT
//
// Without --checkpoint: the installed one, downloaded first if there is none.
// Prints the beats (seconds; "*" marks downbeats) and the tempo. --dump writes
// the stages as raw float32 files (signal22k, spect, c0_* for the first chunk,
// beat_logits, downbeat_logits), the names of the reference dumps.

#include "audio_io.h"
#include "beat_this.h"
#include "beats.h"
#include "model_files.h"

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>

#include <algorithm>
#include <clocale>
#include <cstdio>

using namespace btg;

static void print(const QString &s)
{
    std::fprintf(stderr, "%s\n", s.toLocal8Bit().constData());
}

static void save(const QString &dir, const QString &name, const float *data, std::size_t n)
{
    QFile f(QDir(dir).filePath(name + QStringLiteral(".f32")));
    if (f.open(QIODevice::WriteOnly))
        f.write(reinterpret_cast<const char *>(data), qint64(n * sizeof(float)));
}

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    std::setlocale(LC_NUMERIC, "C"); // machine-readable output
    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Detect beats and downbeats (beat_this)."));
    parser.addHelpOption();
    const QCommandLineOption ckptOpt(QStringLiteral("checkpoint"), QStringLiteral("beat_this checkpoint (.ckpt)."), QStringLiteral("file"));
    const QCommandLineOption threadsOpt(QStringLiteral("threads"), QStringLiteral("Worker threads."), QStringLiteral("n"), QStringLiteral("0"));
    const QCommandLineOption dumpOpt(QStringLiteral("dump"), QStringLiteral("Write intermediate tensors here."), QStringLiteral("dir"));
    const QCommandLineOption spectOpt(QStringLiteral("spect"), QStringLiteral("Use this spectrogram (raw float32, frames x 128) instead of the audio's."), QStringLiteral("file"));
    parser.addOptions({ckptOpt, threadsOpt, dumpOpt, spectOpt});
    parser.addPositionalArgument(QStringLiteral("input"), QStringLiteral("Audio file."));
    parser.process(app);
    if (parser.positionalArguments().size() != 1)
        parser.showHelp(2);
    const QString dump = parser.value(dumpOpt);
    try {
        QElapsedTimer timer;
        timer.start();
        QString checkpoint = parser.value(ckptOpt);
        if (checkpoint.isEmpty()) {
            int shown = -1;
            checkpoint = ensureBeatModel([&](std::optional<double> f, const QString &msg) {
                const int pct = f ? int(*f * 100) : 0;
                if (pct / 10 != shown / 10)
                    print(QStringLiteral("%1 %2%").arg(msg).arg(shown = pct));
            });
            print(QStringLiteral("checkpoint: %1").arg(checkpoint));
            timer.restart();
        }
        const beat_this::Model model(checkpoint);
        print(QStringLiteral("model loaded in %1 s").arg(timer.elapsed() / 1000.0));
        timer.restart();
        const AudioBuffer audio = loadAudio(parser.positionalArguments().front());
        const std::vector<float> mono = beat_this::monoSignal(audio);
        std::vector<float> spect = beat_this::spectrogram(mono);
        if (parser.isSet(spectOpt)) {
            QFile f(parser.value(spectOpt));
            if (!f.open(QIODevice::ReadOnly))
                throw Error(QStringLiteral("Cannot read %1").arg(f.fileName()));
            const QByteArray b = f.readAll();
            spect.assign(reinterpret_cast<const float *>(b.constData()), reinterpret_cast<const float *>(b.constData()) + b.size() / 4);
        }
        print(QStringLiteral("spectrogram in %1 s").arg(timer.elapsed() / 1000.0));
        if (!dump.isEmpty()) {
            save(dump, QStringLiteral("signal22k"), mono.data(), mono.size());
            save(dump, QStringLiteral("spect"), spect.data(), spect.size());
            const int frames = int(spect.size() / beat_this::MelBands);
            const int len = std::min(frames + beat_this::BorderFrames, beat_this::ChunkFrames);
            std::vector<float> c0(std::size_t(len) * beat_this::MelBands, 0.0f);
            std::copy(spect.begin(), spect.begin() + std::ptrdiff_t(len - beat_this::BorderFrames) * beat_this::MelBands,
                      c0.begin() + beat_this::BorderFrames * beat_this::MelBands);
            const auto l = model.predictChunk(c0.data(), len, [&](const char *name, const float *d, std::size_t n) {
                save(dump, QStringLiteral("c0_") + QLatin1String(name), d, n);
            });
            save(dump, QStringLiteral("c0_beat"), l.beat.data(), l.beat.size());
            save(dump, QStringLiteral("c0_downbeat"), l.downbeat.data(), l.downbeat.size());
        }
        timer.restart();
        const beat_this::Logits logits = model.predict(spect, parser.value(threadsOpt).toInt());
        print(QStringLiteral("network in %1 s").arg(timer.elapsed() / 1000.0));
        if (!dump.isEmpty()) {
            save(dump, QStringLiteral("beat_logits"), logits.beat.data(), logits.beat.size());
            save(dump, QStringLiteral("downbeat_logits"), logits.downbeat.data(), logits.downbeat.size());
        }
        std::vector<double> beats, downbeats;
        beat_this::pickPeaks(logits, &beats, &downbeats);
        for (double b : beats) {
            const bool down = std::binary_search(downbeats.begin(), downbeats.end(), b);
            std::printf("%.2f%s\n", b, down ? " *" : "");
        }
        print(QStringLiteral("%1 beats, %2 downbeats").arg(beats.size()).arg(downbeats.size()));
        if (beats.size() >= 2)
            print(QStringLiteral("tempo at the middle: %1 BPM").arg(BeatGrid(beats, downbeats).tempoAt(audio.seconds() / 2), 0, 'f', 1));
    } catch (const Error &e) {
        print(e.message());
        return 1;
    }
    return 0;
}
