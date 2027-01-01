// From demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: the spectra
// are read and written where the model has them. See ../README.md.

#ifndef DSP_HPP
#define DSP_HPP

#include <Eigen/Dense>
#include <complex>
#include <iostream>
#include <string>
#include <tensor.hpp>
#include <unsupported/Eigen/FFT>
#include <vector>

namespace demucscpp
{

const int SUPPORTED_SAMPLE_RATE = 44100;
const int FFT_WINDOW_SIZE = 4096;

const int FFT_HOP_SIZE = 1024; // 25% hop i.e. 75% overlap

// The STFT of a padded segment (2 x n_samples), as Demucs computes it: frames
// of FFT_WINDOW_SIZE samples every FFT_HOP_SIZE, scaled by
// 1 / sqrt(FFT_WINDOW_SIZE), as "complex as channels" tensors. (Upstream also
// computes two frames more on each side, which the model doesn't use.)
struct stft_buffers
{
    int nb_frames;
    std::vector<float> window;
    // sum of the squared windows, counting the two frames on each side
    std::vector<float> normalized_window;
    Eigen::MatrixXf waveforms; // (padded samples, 2 * sources)

    explicit stft_buffers(int n_samples)
        : nb_frames((n_samples - FFT_WINDOW_SIZE) / FFT_HOP_SIZE + 1),
          window(init_const_hann_window()),
          normalized_window(
              init_const_normalized_window(window, nb_frames + 4)){};

    static std::vector<float> init_const_hann_window()
    {
        static constexpr float PI = 3.14159265359F;
        std::vector<float> window(FFT_WINDOW_SIZE);

        // create a periodic hann window
        // by generating L+1 points and deleting the last one
        auto floatN = (float)(FFT_WINDOW_SIZE + 1);

        for (std::size_t n = 0; n < FFT_WINDOW_SIZE; ++n)
        {
            window[n] =
                0.5F * (1.0F - cosf(2.0F * PI * (float)n / (floatN - 1)));
        }

        return window;
    }

    static std::vector<float>
    init_const_normalized_window(const std::vector<float> &window,
                                 int nb_frames)
    {
        float window_normalization_factor =
            FFT_WINDOW_SIZE + FFT_HOP_SIZE * (nb_frames - 1);
        std::vector<float> normalized_window =
            std::vector<float>(window_normalization_factor, 0.0f);

        // Compute the window normalization factor
        // using librosa window_sumsquare to compute the squared window
        // https://github.com/librosa/librosa/blob/main/librosa/filters.py#L1545
        for (int i = 0; i < nb_frames; ++i)
        {
            auto sample = i * FFT_HOP_SIZE;
            for (int j = sample; j < std::min((int)window_normalization_factor,
                                              sample + FFT_WINDOW_SIZE);
                 ++j)
            {
                normalized_window[j] += window[j - sample] * window[j - sample];
            }
        }
        return normalized_window;
    }
};

// waveform: (2, n_samples) -> x: (left re, left im, right re, right im; bins
// 0 .. FFT_WINDOW_SIZE / 2 - 1; frames)
void stft(const stft_buffers &stft_buf, const Eigen::MatrixXf &waveform,
          Eigen::Tensor3dXf &x);

// x: (4 * sources, bins, frames), as above for each source, multiplied by
// `scale` and with `offset` added -> stft_buf.waveforms: left and right of each
// source. x may be only the end of the spectrogram, from `first_frame` on, and
// the waveforms then start there too: their first FFT_WINDOW_SIZE -
// FFT_HOP_SIZE samples are incomplete.
void istft(stft_buffers &stft_buf, const Eigen::Tensor3dXf &x, int first_frame,
           float scale, float offset);

} // namespace demucscpp

#endif // DSP_HPP
