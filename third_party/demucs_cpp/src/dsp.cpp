// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: rewritten
// for speed, parallel over the frames. See ../README.md.

#include "dsp.hpp"
#include "team.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <unsupported/Eigen/FFT>
#include <vector>

namespace
{

using namespace demucscpp;

constexpr int BINS = FFT_WINDOW_SIZE / 2;
constexpr int OVERLAP_FRAMES = FFT_WINDOW_SIZE / FFT_HOP_SIZE - 1;
// Frames per piece of work (at least OVERLAP_FRAMES, see istft).
constexpr int FRAMES = 12;

// Real transforms, unscaled, with half spectra. Each thread has its own, as
// they have working buffers.
Eigen::FFT<float> &fft()
{
    thread_local Eigen::FFT<float> cfg(Eigen::FFT<float>::impl_type(),
                                       Eigen::FFT<float>::Speedy);
    return cfg;
}

} // namespace

void demucscpp::stft(const stft_buffers &stft_buf,
                     const Eigen::MatrixXf &waveform, Eigen::Tensor3dXf &x)
{
    const float scale = 1.0f / std::sqrt(float(FFT_WINDOW_SIZE));
    parallel_chunks(stft_buf.nb_frames, FRAMES, [&](long from, long to)
    {
        std::vector<float> time(FFT_WINDOW_SIZE);
        std::vector<std::complex<float>> spectrum(FFT_WINDOW_SIZE);
        for (long frame = from; frame < to; ++frame)
            for (int c = 0; c < 2; ++c)
            {
                const float *in = waveform.data() + 2 * frame * FFT_HOP_SIZE + c;
                for (int i = 0; i < FFT_WINDOW_SIZE; ++i)
                    time[i] = in[2 * i] * stft_buf.window[i];
                fft().fwd(spectrum.data(), time.data(), FFT_WINDOW_SIZE);
                float *out = &x(2 * c, 0, frame);
                for (int bin = 0; bin < BINS; ++bin)
                {
                    out[4 * bin] = spectrum[bin].real() * scale;
                    out[4 * bin + 1] = spectrum[bin].imag() * scale;
                }
            }
    });
}

void demucscpp::istft(stft_buffers &stft_buf, const Eigen::Tensor3dXf &x,
                      int first_frame, float scale, float offset)
{
    const int rows = x.dimension(0), outputs = rows / 2;
    const int frames = x.dimension(2);
    Eigen::MatrixXf &out = stft_buf.waveforms;
    out.resize((frames + OVERLAP_FRAMES) * FFT_HOP_SIZE, outputs);
    parallel_for(outputs, [&](int o) { out.col(o).setZero(); });

    // Neighbouring pieces overlap: first the even ones, then the odd ones.
    const int pieces = (frames + FRAMES - 1) / FRAMES;
    for (int odd = 0; odd < 2; ++odd)
        parallel_for((pieces + 1 - odd) / 2, [&](int p)
        {
            const int from = (2 * p + odd) * FRAMES;
            const int to = std::min(frames, from + FRAMES);
            std::vector<float> time(FFT_WINDOW_SIZE);
            // the last bin (Nyquist) is always 0
            std::vector<std::complex<float>> spectrum(FFT_WINDOW_SIZE);
            for (int frame = from; frame < to; ++frame)
                for (int o = 0; o < outputs; ++o)
                {
                    const float *in = &x(2 * o, 0, frame);
                    for (int bin = 0; bin < BINS; ++bin)
                        spectrum[bin] = {in[rows * bin] * scale + offset,
                                         in[rows * bin + 1] * scale + offset};
                    fft().inv(time.data(), spectrum.data(), FFT_WINDOW_SIZE);
                    float *dst = &out(long(frame) * FFT_HOP_SIZE, o);
                    for (int i = 0; i < FFT_WINDOW_SIZE; ++i)
                        dst[i] += time[i] * stft_buf.window[i];
                }
        });

    // undo the scaling of stft(), and the windows'
    const float gain = 1.0f / std::sqrt(float(FFT_WINDOW_SIZE));
    parallel_for(outputs, [&](int o)
    {
        float *dst = out.data() + out.rows() * o;
        const float *w = stft_buf.normalized_window.data() +
                         (first_frame + 2) * FFT_HOP_SIZE;
        for (long i = 0; i < out.rows(); ++i)
            dst[i] *= gain / (w[i] + 1e-8f);
    });
}
