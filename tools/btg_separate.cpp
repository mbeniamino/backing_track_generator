// btg-separate: separate an audio file into stems from the command line (for
// testing and benchmarking the separation without the GUI).
//
//   btg-separate [--model-dir DIR] [--threads N] [--seed S] INPUT OUTDIR
//
// Without --model-dir: the installed model, downloaded first if there is none.
//
// Writes OUTDIR/<source>.flac (24-bit) and OUTDIR/manifest.json, in the same
// format as the stem cache.

#include "audio_io.h"
#include "model_files.h"
#include "separation.h"

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <cstdio>

using namespace btg;

static void print(const QString &s)
{
    std::fprintf(stderr, "%s\n", s.toLocal8Bit().constData());
}

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("btg-separate"));

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Separate an audio file into stems with Demucs."));
    parser.addHelpOption();
    QCommandLineOption modelDir(QStringLiteral("model-dir"),
                                QStringLiteral("Folder with <model>.yaml and its .safetensors (default: the installed model)."),
                                QStringLiteral("dir"));
    QCommandLineOption model(QStringLiteral("model"), QStringLiteral("Model name (default: htdemucs_6s)."),
                             QStringLiteral("name"), DefaultModel);
    QCommandLineOption threads(QStringLiteral("threads"),
                               QStringLiteral("Segments separated in parallel (default: one per physical core, within memory limits)."),
                               QStringLiteral("n"), QStringLiteral("0"));
    QCommandLineOption seed(QStringLiteral("seed"), QStringLiteral("Seed of the random time shift (default: 0)."),
                            QStringLiteral("s"), QStringLiteral("0"));
    QCommandLineOption shift(QStringLiteral("shift"),
                             QStringLiteral("Fixed time shift in samples instead of a random one."),
                             QStringLiteral("samples"), QStringLiteral("-1"));
    parser.addOptions({modelDir, model, threads, seed, shift});
    parser.addPositionalArgument(QStringLiteral("input"), QStringLiteral("Audio file to separate."));
    parser.addPositionalArgument(QStringLiteral("outdir"), QStringLiteral("Folder for the stems."));
    parser.process(app);
    const QStringList args = parser.positionalArguments();
    if (args.size() != 2)
        parser.showHelp(2);

    try {
        QElapsedTimer timer;
        timer.start();
        const AudioBuffer mix = loadAudio(args[0]);
        print(QStringLiteral("Loaded %1: %2 s at %3 Hz (%4 ms)")
                  .arg(QFileInfo(args[0]).fileName())
                  .arg(mix.seconds(), 0, 'f', 1)
                  .arg(mix.sampleRate)
                  .arg(timer.restart()));

        QString dir = parser.value(modelDir);
        if (dir.isEmpty())
            dir = ensureModel(parser.value(model), [](std::optional<double> f, const QString &msg) {
                std::fprintf(stderr, "\r%s %3d %%", msg.toLocal8Bit().constData(), f ? int(*f * 100) : 0);
            });
        const SeparationModel sep(dir, parser.value(model));
        print(QStringLiteral("Loaded model %1: %2 (%3 ms)")
                  .arg(sep.name(), sep.sources().join(QStringLiteral(", ")))
                  .arg(timer.restart()));

        SeparationOptions options;
        options.threads = parser.value(threads).toInt();
        options.seed = parser.value(seed).toUInt();
        options.shiftOffset = parser.value(shift).toInt();
        if (options.threads <= 0)
            options.threads = SeparationModel::defaultThreads();
        print(QStringLiteral("Separating with %1 threads").arg(options.threads));
        int lastPercent = -1;
        const auto stems = sep.separate(mix, options, [&](std::optional<double> f, const QString &) {
            const int percent = f ? int(*f * 100) : -1;
            if (percent != lastPercent && percent % 5 == 0) {
                std::fprintf(stderr, "\r%3d %%", percent);
                lastPercent = percent;
            }
        });
        const qint64 separationMs = timer.restart();
        print(QStringLiteral("\nSeparated in %1 s (%2x real time)")
                  .arg(separationMs / 1000.0, 0, 'f', 1)
                  .arg(mix.seconds() / (separationMs / 1000.0), 0, 'f', 2));

        const QDir out(args[1]);
        if (!out.mkpath(QStringLiteral(".")))
            throw Error(QStringLiteral("Could not create %1").arg(args[1]));
        QJsonArray entries;
        for (const Stem &stem : stems) {
            const QString file = stem.name + QStringLiteral(".flac");
            const double gain = writeFlac(out.filePath(file), stem.audio);
            entries.append(QJsonObject{{QStringLiteral("name"), stem.name},
                                       {QStringLiteral("file"), file},
                                       {QStringLiteral("gain"), gain}});
        }
        const QJsonObject manifest{{QStringLiteral("version"), 1},
                                   {QStringLiteral("model"), sep.name()},
                                   {QStringLiteral("source"), QFileInfo(args[0]).fileName()},
                                   {QStringLiteral("sample_rate"), sep.sampleRate()},
                                   {QStringLiteral("stems"), entries}};
        QFile mf(out.filePath(QStringLiteral("manifest.json")));
        if (!mf.open(QIODevice::WriteOnly) || mf.write(QJsonDocument(manifest).toJson()) < 0)
            throw Error(QStringLiteral("Could not write %1").arg(mf.fileName()));
        print(QStringLiteral("Wrote %1 stems to %2 (%3 ms)").arg(stems.size()).arg(args[1]).arg(timer.elapsed()));
    } catch (const Error &e) {
        print(e.message());
        return 1;
    }
    return 0;
}
