// btg-play: play an audio file, a cached separation or a project through the
// engine, with real-time transposition and tempo change (for listening tests
// before the UI exists).
//
//   btg-play [options] INPUT
//
// INPUT: an audio file, a stem cache folder (manifest.json) or a project folder.

#include "audio_io.h"
#include "beats.h"
#include "engine.h"
#include "project.h"
#include "stem_cache.h"
#include "timefmt.h"

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>

#include <chrono>
#include <cstdio>
#include <thread>

using namespace btg;

static void print(const QString &s)
{
    std::fprintf(stderr, "%s\n", s.toLocal8Bit().constData());
}

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Play a song or its stems through the playback engine."));
    parser.addHelpOption();
    const QCommandLineOption semitones(QStringLiteral("semitones"), QStringLiteral("Transpose (-12..12, in steps of 0.5)."),
                                       QStringLiteral("n"), QStringLiteral("0"));
    const QCommandLineOption speed(QStringLiteral("speed"), QStringLiteral("Tempo in percent (50..150)."),
                                   QStringLiteral("pct"), QStringLiteral("100"));
    const QCommandLineOption start(QStringLiteral("start"), QStringLiteral("Start at this time (seconds)."),
                                   QStringLiteral("s"), QStringLiteral("0"));
    const QCommandLineOption seconds(QStringLiteral("seconds"), QStringLiteral("Stop after this long (default: to the end)."),
                                     QStringLiteral("s"));
    const QCommandLineOption mute(QStringLiteral("mute"), QStringLiteral("Mute a track (repeatable)."),
                                  QStringLiteral("name"));
    const QCommandLineOption solo(QStringLiteral("solo"), QStringLiteral("Solo a track (repeatable)."),
                                  QStringLiteral("name"));
    const QCommandLineOption loop(QStringLiteral("loop"), QStringLiteral("Loop between two times, e.g. 10,18."),
                                  QStringLiteral("a,b"));
    const QCommandLineOption metronome(QStringLiteral("metronome"), QStringLiteral("Add the metronome track."));
    const QCommandLineOption countIn(QStringLiteral("count-in"), QStringLiteral("One bar of clicks before playing."));
    parser.addOptions({semitones, speed, start, seconds, mute, solo, loop, metronome, countIn});
    parser.addPositionalArgument(QStringLiteral("input"), QStringLiteral("Audio file, stem cache folder or project."));
    parser.process(app);
    if (parser.positionalArguments().size() != 1)
        parser.showHelp(2);
    const QString input = parser.positionalArguments().first();

    try {
        std::vector<Track> tracks;
        int sr = 0;
        std::optional<BeatGrid> grid;
        if (isProject(input)) {
            LoadedProject p = loadProject(input);
            sr = p.settings.sampleRate;
            for (std::size_t i = 0; i < p.datas.size(); ++i)
                tracks.push_back({p.settings.tracks[i].name, std::make_shared<AudioBuffer>(std::move(p.datas[i]))});
            if (p.settings.beats)
                grid = BeatGrid::fromJson(*p.settings.beats);
        } else if (isCached(input)) {
            LoadedStems s = loadStems(input);
            sr = s.sampleRate;
            for (Stem &st : s.stems)
                tracks.push_back({st.name, std::make_shared<AudioBuffer>(std::move(st.audio))});
            grid = readBeatsFile(QDir(input).filePath(BeatsFileName));
        } else {
            AudioBuffer a = loadAudio(input);
            sr = a.sampleRate;
            tracks.push_back({QStringLiteral("song"), std::make_shared<AudioBuffer>(std::move(a))});
        }
        if (grid && isStubGrid(*grid))
            grid.reset(); // the old stub's: redo it
        if (!grid && (parser.isSet(metronome) || parser.isSet(countIn))) {
            AudioBuffer mix = *tracks.front().audio;
            for (std::size_t i = 1; i < tracks.size(); ++i)
                for (std::size_t j = 0; j < std::min(mix.samples.size(), tracks[i].audio->samples.size()); ++j)
                    mix.samples[j] += tracks[i].audio->samples[j];
            std::fprintf(stderr, "Detecting beats...\n");
            grid = defaultBeatDetector()(mix, {}, nullptr);
        }
        for (Track &t : tracks) {
            t.mute = parser.values(mute).contains(t.name);
            t.solo = parser.values(solo).contains(t.name);
        }
        QStringList names;
        for (const Track &t : tracks)
            names << t.name;

        const double st = parser.value(semitones).toDouble();
        const int sp = parser.value(speed).toInt();
        const double tempo = sp / 100.0;
        const long long songFrames = (long long)tracks.front().audio->frames();
        // The metronome at a tempo: click times scaled by 1 / tempo, as long as the song at that tempo.
        auto metronomeAt = [&](double t) {
            const BeatGrid g = effectiveGrid(*grid, {});
            std::vector<double> beats, downs;
            for (double b : g.beats())
                beats.push_back(b / t);
            for (double d : g.downbeats())
                downs.push_back(d / t);
            return std::make_shared<AudioBuffer>(metronomeAudio(
                BeatGrid(beats, downs), std::size_t(processedLength(songFrames, int(std::lround(t * 100)))), sr));
        };
        if (parser.isSet(metronome)) {
            Track m{QStringLiteral("metronome"), metronomeAt(1.0)}; // loaded at the original tempo
            m.kind = Track::Kind::Metronome;
            tracks.insert(tracks.begin(), m);
        }

        AudioEngine engine;
        engine.load(tracks, sr);
        if (!engine.deviceError().isEmpty())
            throw Error(engine.deviceError());
        if (st != 0 || sp != 100) {
            std::vector<NamedAudio> audio;
            for (const Track &t : tracks)
                if (t.kind == Track::Kind::Audio)
                    audio.push_back({t.name, t.audio});
            const double startS = parser.value(start).toDouble();
            auto session = std::make_shared<StreamSession>(audio, sr, st, sp, processedLength(songFrames, sp),
                                                           (long long)std::llround(startS * sr / tempo));
            std::vector<AudioPtr> datas(tracks.size()); // null: keep (stems play from the session)
            if (parser.isSet(metronome))
                datas[0] = metronomeAt(tempo); // the metronome at the playing tempo
            engine.setStream(session, tempo, datas);
        }
        if (parser.isSet(loop)) {
            const QStringList ab = parser.value(loop).split(QLatin1Char(','));
            engine.setLoop(ab.value(0).toDouble(), ab.value(1).toDouble());
        }
        engine.seek(parser.value(start).toDouble());
        if (parser.isSet(countIn)) {
            const BeatGrid g = effectiveGrid(*grid, {});
            const CountIn ci = btg::countIn(g, engine.startPosition(), int(std::lround(sr / tempo)));
            engine.playWithCountIn(std::make_shared<AudioBuffer>(ci.audio), ci.start);
        } else {
            engine.play();
        }
        print(QStringLiteral("Playing %1 (%2) at %3 semitones, %4 %; Ctrl+C to stop")
                  .arg(QFileInfo(input).fileName(), names.join(QStringLiteral(", ")))
                  .arg(st)
                  .arg(sp));

        const auto t0 = std::chrono::steady_clock::now();
        const double limit = parser.isSet(seconds) ? parser.value(seconds).toDouble() : 1e9;
        while (engine.isPlaying()
               && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < limit) {
            std::fprintf(stderr, "\r%s / %s ", formatTime(engine.position()).toLocal8Bit().constData(),
                         formatTime(engine.duration()).toLocal8Bit().constData());
            if (auto e = engine.streamError())
                throw Error(*e);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::fprintf(stderr, "\n");
        print(QStringLiteral("Underruns: %1").arg(engine.underruns()));
    } catch (const Error &e) {
        print(e.message());
        return 1;
    }
    return 0;
}
