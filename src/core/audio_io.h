#pragma once

#include "audio.h"
#include "errors.h"

#include <QString>

#include <optional>

namespace btg {

class AudioLoadError : public Error
{
public:
    using Error::Error;
};

class AudioWriteError : public Error
{
public:
    using Error::Error;
};

// Sample rate used when decoding with ffmpeg (also what Demucs works at).
constexpr int FfmpegSampleRate = 44100;

// Load an audio file as stereo float. Uses libsndfile when it supports the
// format (WAV, FLAC, Ogg, MP3), otherwise decodes with ffmpeg (m4a, aac, ...).
AudioBuffer loadAudio(const QString &path);

// loadAudio() then multiply by `gain` (the value writeFlac() returned).
AudioBuffer loadAudioScaled(const QString &path, double gain = 1.0);

// Mono or multichannel interleaved audio -> stereo.
AudioBuffer toStereo(const float *interleaved, std::size_t frames, int channels, int sampleRate);

// Formats audio can be written in, chosen by file extension.
enum class AudioFormat { Wav, Flac, Mp3, Ogg };

// The format for a file name's extension (case-insensitive), if supported.
std::optional<AudioFormat> formatForPath(const QString &path);

// File dialog filter listing the supported formats.
QString audioFileFilters();

// Write interleaved stereo float audio: WAV/FLAC 24-bit, MP3 VBR, Ogg Vorbis.
// Not atomic (see render.h for that). Throws AudioWriteError.
void writeAudio(const QString &path, const float *interleaved, std::size_t frames, int sampleRate,
                AudioFormat format);

// Write 24-bit FLAC. FLAC is integer-based, so audio peaking above full scale
// is scaled down; the returned gain restores it (pass it to loadAudioScaled).
// Returns 1.0 when no scaling was needed.
double writeFlac(const QString &path, const AudioBuffer &audio);

} // namespace btg
