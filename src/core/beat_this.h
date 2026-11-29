#pragma once

// Beat and downbeat detection: a C++ port of the inference of beat_this
// (https://github.com/CPJKU/beat_this, MIT, Copyright (c) 2024 Institute of
// Computational Perception, JKU Linz), the detector the Python app uses, with
// its "final0" weights read directly from the official checkpoint. The
// transformer follows beat_this' roformer.py, adapted from Phil Wang's BS-RoFormer,
// and rotary-embedding-torch (both MIT, Copyright (c) 2021 Phil Wang). See
// THIRD_PARTY_NOTICES.md.
//
// Pipeline (as beat_this.inference.Audio2Beats with dbn=False): mono mix at
// 22050 Hz -> log-mel spectrogram (50 frames/s) -> the network, over 30 s
// chunks -> beat/downbeat logits per frame -> peak picking.

#include "audio.h"
#include "errors.h"

#include <QString>

#include <functional>
#include <memory>
#include <vector>

namespace btg::beat_this {

constexpr int SampleRate = 22050;
constexpr int Fps = 50;
constexpr int MelBands = 128;
constexpr int ChunkFrames = 1500;
constexpr int BorderFrames = 6;

// The log-mel spectrogram of a mono 22050 Hz signal: frames x MelBands, row-major.
// 1 + samples / 441 frames. (torchaudio MelSpectrogram with beat_this' settings,
// then log1p(1000 x).)
std::vector<float> spectrogram(const std::vector<float> &mono, int *frames = nullptr);

// Mono mix of `audio`, at SampleRate.
std::vector<float> monoSignal(const AudioBuffer &audio, const CancelFlag *cancel = nullptr);

struct Logits
{
    std::vector<float> beat, downbeat; // one per spectrogram frame
};

// Tensors seen during the forward pass of one chunk (for tests), named as in
// the reference dumps: "stem", "block0".."block2" (layout frequency, time,
// channel), "frontend", "transformer" (time, feature).
using Probe = std::function<void(const char *name, const float *data, std::size_t size)>;

class Model
{
public:
    // Loads the checkpoint (torch.save format). Throws CheckpointError (an Error).
    explicit Model(const QString &checkpointPath);
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    // Logits for one chunk of at most ChunkFrames frames (spect: frames x MelBands).
    // Throws Cancelled (checked between layers).
    Logits predictChunk(const float *spect, int frames, const Probe &probe = {}, const CancelFlag *cancel = nullptr) const;

    // Logits for a whole spectrogram: overlapping chunks, run on `threads`
    // threads (0 = automatic), merged as beat_this does ("keep_first").
    Logits predict(const std::vector<float> &spect, int threads = 0, const CancelFlag *cancel = nullptr,
                   const std::function<void(double)> &progress = {}) const;

private:
    struct Weights;
    std::unique_ptr<Weights> m;
};

// Peak picking ("minimal" postprocessing): beats and downbeats, in seconds.
// Downbeats are moved onto the nearest beat.
void pickPeaks(const Logits &logits, std::vector<double> *beats, std::vector<double> *downbeats);

// Chunk start frames (may be negative: zero padding), as beat_this' split_piece.
std::vector<int> chunkStarts(int frames);

} // namespace btg::beat_this
