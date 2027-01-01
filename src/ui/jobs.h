#pragma once

// Long operations in a background thread, reported as Qt signals (queued to the
// GUI thread).

#include "beats.h"
#include "errors.h"
#include "separation.h"
#include "transpose.h"

#include <QObject>
#include <QPointer>
#include <QString>
#include <QThread>

#include <functional>
#include <thread>

namespace btg {

// Separate a song into a stem cache folder (beats are detected too). Without a
// model installed, downloads it first. Runs in a QThread (the download needs
// an event loop).
class SeparationJob : public QObject
{
    Q_OBJECT

public:
    // detectBeats: for the stems' beats.json (none: no beats).
    SeparationJob(QString input, QString stemDir, BeatDetectFn detectBeats = {}, QObject *parent = nullptr);
    ~SeparationJob() override; // cancels and waits
    void start();
    void cancel(); // stops and waits for the thread (a fraction of a second)
    const QString &stemDir() const { return m_stemDir; }

Q_SIGNALS:
    void progress(double fraction, const QString &message); // fraction < 0: indeterminate
    void finished(const QString &stemDir);
    void failed(const QString &message);

private:
    QString m_input, m_stemDir;
    BeatDetectFn m_detectBeats;
    CancelFlag m_cancel{false};
    QThread *m_thread = nullptr;
};

// Detect the beats of the sum of some tracks (a song's stems, a project's
// tracks), writing them to `beatsFile` if given. Runs in a QThread (the first
// use downloads the model).
class BeatJob : public QObject
{
    Q_OBJECT

public:
    BeatJob(std::vector<AudioPtr> tracks, QString beatsFile, BeatDetectFn detect, QObject *parent = nullptr);
    ~BeatJob() override; // cancels and waits
    void start();
    void cancel(); // stops and waits for the thread
    // After finished(): the grid.
    const BeatGrid &grid() const { return m_grid; }

Q_SIGNALS:
    void progress(double fraction, const QString &message); // fraction < 0: indeterminate
    void finished();
    void failed(const QString &message);

private:
    std::vector<AudioPtr> m_tracks;
    QString m_beatsFile;
    BeatDetectFn m_detect;
    BeatGrid m_grid;
    CancelFlag m_cancel{false};
    QThread *m_thread = nullptr;
};

// Offline transposition and tempo change of all tracks (for rendering).
class TransposeJob : public QObject
{
    Q_OBJECT

public:
    TransposeJob(std::vector<NamedAudio> tracks, double semitones, int speed, QObject *parent = nullptr);
    ~TransposeJob() override;
    void start();
    void cancel();
    // After finished(): the processed tracks.
    const std::vector<AudioPtr> &result() const { return m_result; }

Q_SIGNALS:
    void progress(double fraction);
    void finished();
    void failed(const QString &message);
    void done(); // always last (also after a cancel)

private:
    std::vector<NamedAudio> m_tracks;
    double m_semitones;
    int m_speed;
    std::vector<AudioPtr> m_result;
    CancelFlag m_cancel{false};
    std::thread m_thread;
};

// Run `work` in a QThread; then, in the GUI thread (if `context` still exists),
// `onDone(error)` with an empty error on success.
inline void runInBackground(QObject *context, std::function<void()> work,
                            std::function<void(const QString &error)> onDone)
{
    QPointer<QObject> guard(context);
    auto error = std::make_shared<QString>();
    QThread *thread = QThread::create([work = std::move(work), error] {
        try {
            work();
        } catch (const Error &e) {
            *error = e.message();
        } catch (const std::exception &e) {
            *error = QString::fromUtf8(e.what());
        }
    });
    QObject::connect(thread, &QThread::finished, context, [thread, error, onDone = std::move(onDone), guard] {
        thread->deleteLater();
        if (guard)
            onDone(*error);
    });
    thread->start();
}

} // namespace btg
