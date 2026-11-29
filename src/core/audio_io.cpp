#include "audio_io.h"

#include <QFile>
#include <QFileInfo>
#include <QProcess>
#include <QStandardPaths>

#ifdef _WIN32
#define ENABLE_SNDFILE_WINDOWS_PROTOTYPES 1
#endif
#include <sndfile.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

namespace btg {

namespace {

constexpr double FlacHeadroom = 0.999;

struct SndfileCloser
{
    void operator()(SNDFILE *f) const { sf_close(f); }
};
using SndfilePtr = std::unique_ptr<SNDFILE, SndfileCloser>;

SndfilePtr openSndfile(const QString &path, int mode, SF_INFO *info)
{
#ifdef _WIN32
    return SndfilePtr(sf_wchar_open(reinterpret_cast<const wchar_t *>(path.utf16()), mode, info));
#else
    return SndfilePtr(sf_open(QFile::encodeName(path).constData(), mode, info));
#endif
}

AudioBuffer decodeWithFfmpeg(const QString &path)
{
    const QString name = QFileInfo(path).fileName();
    const QString ffmpeg = QStandardPaths::findExecutable(QStringLiteral("ffmpeg"));
    if (ffmpeg.isEmpty())
        throw AudioLoadError(QStringLiteral("Can't open %1: this format needs ffmpeg, which isn't installed. "
                                            "WAV, FLAC, MP3 and Ogg files open without it.")
                                 .arg(name));
    QProcess proc;
    proc.start(ffmpeg, {QStringLiteral("-v"), QStringLiteral("error"), QStringLiteral("-nostdin"),
                        QStringLiteral("-i"), path, QStringLiteral("-f"), QStringLiteral("f32le"),
                        QStringLiteral("-ac"), QStringLiteral("2"), QStringLiteral("-ar"),
                        QString::number(FfmpegSampleRate), QStringLiteral("-")});
    if (!proc.waitForStarted())
        throw AudioLoadError(QStringLiteral("Could not run ffmpeg to decode %1").arg(name));
    proc.closeWriteChannel();
    QByteArray data;
    while (proc.state() != QProcess::NotRunning) {
        proc.waitForReadyRead(-1);
        data += proc.readAllStandardOutput();
    }
    data += proc.readAllStandardOutput();
    if (proc.exitStatus() != QProcess::NormalExit || proc.exitCode() != 0) {
        QString msg = QString::fromUtf8(proc.readAllStandardError()).trimmed();
        if (msg.isEmpty())
            msg = QStringLiteral("unknown error");
        throw AudioLoadError(QStringLiteral("Could not decode %1: %2").arg(name, msg));
    }
    const std::size_t frames = std::size_t(data.size()) / (2 * sizeof(float));
    AudioBuffer out(frames, FfmpegSampleRate);
    std::memcpy(out.samples.data(), data.constData(), frames * 2 * sizeof(float));
    return out;
}

} // namespace

AudioBuffer toStereo(const float *interleaved, std::size_t frames, int channels, int sampleRate)
{
    AudioBuffer out(frames, sampleRate);
    for (std::size_t i = 0; i < frames; ++i) {
        const float *in = interleaved + i * channels;
        out.samples[2 * i] = in[0];
        out.samples[2 * i + 1] = channels > 1 ? in[1] : in[0];
    }
    return out;
}

AudioBuffer loadAudio(const QString &path)
{
    const QFileInfo fi(path);
    if (!fi.isFile())
        throw AudioLoadError(QStringLiteral("File not found: %1").arg(path));

    AudioBuffer out;
    SF_INFO info{};
    if (SndfilePtr f = openSndfile(path, SFM_READ, &info)) {
        if (info.channels < 1 || info.frames < 0)
            throw AudioLoadError(QStringLiteral("Invalid audio file: %1").arg(fi.fileName()));
        std::vector<float> data(std::size_t(info.frames) * info.channels);
        const sf_count_t read = sf_readf_float(f.get(), data.data(), info.frames);
        if (read < 0)
            throw AudioLoadError(QStringLiteral("Could not read %1").arg(fi.fileName()));
        out = toStereo(data.data(), std::size_t(read), info.channels, info.samplerate);
    } else {
        out = decodeWithFfmpeg(path);
    }
    if (out.empty())
        throw AudioLoadError(QStringLiteral("No audio in %1").arg(fi.fileName()));
    return out;
}

AudioBuffer loadAudioScaled(const QString &path, double gain)
{
    AudioBuffer out = loadAudio(path);
    if (gain != 1.0) {
        const float g = float(gain);
        for (float &s : out.samples)
            s *= g;
    }
    return out;
}

std::optional<AudioFormat> formatForPath(const QString &path)
{
    const QString ext = QFileInfo(path).suffix().toLower();
    if (ext == QLatin1String("wav"))
        return AudioFormat::Wav;
    if (ext == QLatin1String("flac"))
        return AudioFormat::Flac;
    if (ext == QLatin1String("mp3"))
        return AudioFormat::Mp3;
    if (ext == QLatin1String("ogg"))
        return AudioFormat::Ogg;
    return std::nullopt;
}

QString audioFileFilters()
{
    return QStringLiteral("WAV (*.wav);;FLAC (*.flac);;MP3 (*.mp3);;Ogg Vorbis (*.ogg)");
}

void writeAudio(const QString &path, const float *interleaved, std::size_t frames, int sampleRate,
                AudioFormat format)
{
    SF_INFO info{};
    info.samplerate = sampleRate;
    info.channels = AudioBuffer::channels;
    double compression = -1;
    switch (format) {
    case AudioFormat::Wav:
        info.format = SF_FORMAT_WAV | SF_FORMAT_PCM_24;
        break;
    case AudioFormat::Flac:
        info.format = SF_FORMAT_FLAC | SF_FORMAT_PCM_24;
        break;
    case AudioFormat::Mp3:
        info.format = SF_FORMAT_MPEG | SF_FORMAT_MPEG_LAYER_III;
        compression = 0.2; // high quality VBR
        break;
    case AudioFormat::Ogg:
        info.format = SF_FORMAT_OGG | SF_FORMAT_VORBIS;
        compression = 0.3;
        break;
    }
    const QString name = QFileInfo(path).fileName();
    SndfilePtr f = openSndfile(path, SFM_WRITE, &info);
    if (!f)
        throw AudioWriteError(QStringLiteral("Could not write %1: %2").arg(name, QString::fromUtf8(sf_strerror(nullptr))));
    sf_command(f.get(), SFC_SET_CLIPPING, nullptr, SF_TRUE);
    if (format == AudioFormat::Mp3) {
        int mode = SF_BITRATE_MODE_VARIABLE;
        sf_command(f.get(), SFC_SET_BITRATE_MODE, &mode, sizeof(mode));
    }
    if (compression >= 0)
        sf_command(f.get(), SFC_SET_COMPRESSION_LEVEL, &compression, sizeof(compression));
    if (sf_writef_float(f.get(), interleaved, sf_count_t(frames)) != sf_count_t(frames))
        throw AudioWriteError(QStringLiteral("Could not write %1: %2").arg(name, QString::fromUtf8(sf_strerror(f.get()))));
    if (sf_close(f.release()) != 0)
        throw AudioWriteError(QStringLiteral("Could not write %1").arg(name));
}

double writeFlac(const QString &path, const AudioBuffer &audio)
{
    float peak = 0.0f;
    for (float s : audio.samples)
        peak = std::max(peak, std::abs(s));
    const double gain = peak > FlacHeadroom ? peak / FlacHeadroom : 1.0;

    if (gain == 1.0) {
        writeAudio(path, audio.samples.data(), audio.frames(), audio.sampleRate, AudioFormat::Flac);
    } else {
        std::vector<float> scaled(audio.samples);
        const float g = float(1.0 / gain);
        for (float &s : scaled)
            s *= g;
        writeAudio(path, scaled.data(), audio.frames(), audio.sampleRate, AudioFormat::Flac);
    }
    return gain;
}

} // namespace btg
