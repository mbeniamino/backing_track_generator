// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: v3 code removed; no string formatting in progress reports;
// several threads per segment (team.hpp).
// See ../README.md.

#include "crosstransformer.hpp"
#include "dsp.hpp"
#include "encdec.hpp"
#include "layers.hpp"
#include "model.hpp"
#include "profile.hpp"
#include "team.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

// Function to do reflection padding
static void reflect_padding(Eigen::MatrixXf &padded_mix,
                            const Eigen::MatrixXf &mix, int left_padding,
                            int right_padding)
{
    // Assumes padded_mix has size (2, N + left_padding + right_padding)
    // Assumes mix has size (2, N)

    int N = mix.cols(); // The original number of columns

    // Copy the original mix into the middle of padded_mix
    padded_mix.block(0, left_padding, 2, N) = mix;

    // Reflect padding on the left
    for (int i = 0; i < left_padding; ++i)
    {
        padded_mix.block(0, left_padding - 1 - i, 2, 1) = mix.block(0, i, 2, 1);
    }

    // Reflect padding on the right
    for (int i = 0; i < right_padding; ++i)
    {
        padded_mix.block(0, N + left_padding + i, 2, 1) =
            mix.block(0, N - 1 - i, 2, 1);
    }
}

using demucscpp::parallel_chunks;
using demucscpp::parallel_for;

// x = (x - mean) / (1e-5 + std); returns mean and std.
static std::pair<float, float> normalize(Eigen::Tensor3dXf &x)
{
    using Array = Eigen::Map<Eigen::ArrayXf>;
    constexpr long CHUNK = 65536;
    const long n = x.size();
    std::vector<double> sum((n + CHUNK - 1) / CHUNK), squares(sum.size());
    parallel_chunks(n, CHUNK, [&](long from, long to)
    {
        const auto v = Array(x.data() + from, to - from).cast<double>();
        sum[from / CHUNK] = v.sum();
        squares[from / CHUNK] = v.square().sum();
    });
    const double mean = std::accumulate(sum.begin(), sum.end(), 0.0) / n;
    const double total = std::accumulate(squares.begin(), squares.end(), 0.0);
    const float m = float(mean);
    const float std_ =
        float(std::sqrt(std::max(0.0, total - n * mean * mean) / (n - 1)));
    parallel_chunks(n, CHUNK, [&](long from, long to)
    {
        Array v(x.data() + from, to - from);
        v = (v - m) / (std_ + 1e-5f);
    });
    return {m, std_};
}

void demucscpp::model_inference(
    const struct demucscpp::demucs_model &model,
    struct demucscpp::demucs_segment_buffers &buffers,
    struct demucscpp::stft_buffers &stft_buf, demucscpp::ProgressCallback cb,
    float current_progress, float segment_progress, int tail_frames)
{
    DEMUCS_PROFILE_SCOPE("model_inference");
    // apply demucs inference

    // pad buffers.pad on the left, reflect
    // pad buffers.pad_end on the right, reflect
    // copy buffers.mix into buffers.padded_mix with reflect padding as above
    reflect_padding(buffers.padded_mix, buffers.mix, buffers.pad,
                    buffers.pad_end);

    // x: the spectrogram, with real and imaginary parts as channels (CaC):
    // (4, 2048 bins, frames)
    demucscpp::stft(stft_buf, buffers.padded_mix, buffers.x);

    // apply following pytorch operations to both inputs:
    //  mean = x.mean(dim=(1, 2, 3), keepdim=True)
    //  std = x.std(dim=(1, 2, 3), keepdim=True)
    //  x = (x - mean) / (1e-5 + std)
    float mean, std_, meant, stdt;
    std::tie(mean, std_) = normalize(buffers.x);
    Eigen::Map<Eigen::MatrixXf>(buffers.xt.data(), 2, buffers.mix.cols()) =
        buffers.mix;
    std::tie(meant, stdt) = normalize(buffers.xt);

    const auto report = [&](int step, const char *message)
    { cb(current_progress + segment_progress * step / 26.0f, message); };
    report(0, "Normalized");

    /* HEART OF INFERENCE CODE HERE !! */
    // The frequency and the time branch are independent except in the
    // transformer: each level of both is processed at the same time.
    Eigen::Tensor3dXf *x[] = {&buffers.x_0, &buffers.x_1, &buffers.x_2, &buffers.x_3};
    Eigen::Tensor3dXf *xt[] = {&buffers.xt_0, &buffers.xt_1, &buffers.xt_2, &buffers.xt_3};
    Eigen::Tensor3dXf *saved[] = {&buffers.saved_0, &buffers.saved_1,
                                  &buffers.saved_2, &buffers.saved_3};
    Eigen::Tensor3dXf *savedt[] = {&buffers.savedt_0, &buffers.savedt_1,
                                   &buffers.savedt_2, &buffers.savedt_3};
    for (int level = 0; level < 4; ++level)
    {
        parallel_for(2, [&](int branch)
        {
            if (branch == 1)
            {
                demucscpp::apply_time_encoder(
                    model, level, level == 0 ? buffers.xt : *savedt[level - 1],
                    *savedt[level]);
                return;
            }
            demucscpp::apply_freq_encoder(
                model, level, level == 0 ? buffers.x : *saved[level - 1],
                *saved[level]);
            if (level == 0)
            {
                // absorb both scaling factors in one expression
                //   i.e. eliminate const float freq_emb_scale = 0.2f;
                const float emb_scale = 10.0f * 0.2f;
                const Eigen::MatrixXf emb =
                    model.freq_emb_embedding_weight.transpose() * emb_scale;
                Eigen::Tensor3dXf &y = *saved[0];
                parallel_for(int(y.dimension(2)), [&](int frame)
                {
                    Eigen::Map<Eigen::MatrixXf>(&y(0, 0, frame), y.dimension(0),
                                                y.dimension(1)) += emb;
                });
            }
        });
        report(2 * level + 2, "Encoder");
    }
    // the transformer works in place, and the decoder needs its input too
    *x[3] = *saved[3];
    *xt[3] = *savedt[3];

    if (model.is_4sources)
    {
        auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
            model.crosstransformer.get());
        // bottom channels = 512

        /*****************************/
        /*  FREQ CHANNEL UPSAMPLING  */
        /*****************************/
        int n_stft_frames = buffers.x_3.dimension(2);

        // Reshape buffers.x_3 into x_3_reshaped
        // Apply the conv1d function
        // Reshape back to 512x8x336 and store in buffers.x_3_channel_upsampled
        Eigen::Tensor3dXf x_3_reshaped = buffers.x_3.reshape(
            Eigen::array<int, 3>({1, 384, 8 * n_stft_frames}));
        Eigen::Tensor3dXf x_3_reshaped_upsampled =
            demucscpp::conv1d<384, 512, 1, 1, 0, 1>(
                x_3_reshaped, ct_4s->channel_upsampler_weight,
                ct_4s->channel_upsampler_bias);
        buffers.x_3_channel_upsampled = x_3_reshaped_upsampled.reshape(
            Eigen::array<int, 3>({512, 8, n_stft_frames}));

        cb(current_progress + segment_progress * 8.0f / 26.0f,
           "Freq channels upsampled");

        /*****************************/
        /*  TIME CHANNEL UPSAMPLING  */
        /*****************************/

        // for time channel upsampling
        // apply upsampler directly to xt_3 no reshaping drama needed
        buffers.xt_3_channel_upsampled =
            demucscpp::conv1d<384, 512, 1, 1, 0, 1>(
                buffers.xt_3, ct_4s->channel_upsampler_t_weight,
                ct_4s->channel_upsampler_t_bias);

        cb(current_progress + segment_progress * 8.0f / 26.0f,
           "Time channels upsampled");

        /*************************/
        /*  CROSS-TRANSFORMER!  */
        /************************/
        demucscpp::apply_crosstransformer(model, buffers.x_3_channel_upsampled,
                                          buffers.xt_3_channel_upsampled, cb,
                                          current_progress, segment_progress);
        cb(current_progress + segment_progress * 18.0f / 26.0f,
           "Crosstransformer finished");

        // reshape buffers.x_3_channel_upsampled into 1, 512, 2688
        // when skipping the crosstransformer
        // Eigen::Tensor3dXf x_3_reshaped_upsampled_2 =
        // buffers.x_3_channel_upsampled.reshape(Eigen::array<int, 3>({1, 512,
        // 8*336})); buffers.x_3_channel_upsampled = x_3_reshaped_upsampled_2;

        // then apply the conv1d_2d function

        Eigen::Tensor3dXf x_3_reshaped_downsampled =
            demucscpp::conv1d<512, 384, 1, 1, 0, 0>(
                buffers.x_3_channel_upsampled,
                ct_4s->channel_downsampler_weight,
                ct_4s->channel_downsampler_bias);
        buffers.x_3 = x_3_reshaped_downsampled.reshape(
            Eigen::array<int, 3>({384, 8, n_stft_frames}));
        cb(current_progress + segment_progress * 18.0f / 26.0f,
           "Freq channels downsampled");

        // apply upsampler directly to xt_3
        buffers.xt_3 = demucscpp::conv1d<512, 384, 1, 1, 0, 0>(
            buffers.xt_3_channel_upsampled, ct_4s->channel_downsampler_t_weight,
            ct_4s->channel_downsampler_t_bias);
        cb(current_progress + segment_progress * 18.0f / 26.0f,
           "Time channels downsampled");
    }
    else
    {
        /*************************/
        /*  CROSS-TRANSFORMER!  */
        /************************/
        demucscpp::apply_crosstransformer(model, buffers.x_3, buffers.xt_3, cb,
                                          current_progress, segment_progress);
        // from (1, 384, 2688) to (384, 8, 336): the same memory layout
        buffers.x_3.resize(384, 8, buffers.x_3.dimension(2) / 8);

        cb(current_progress + segment_progress * 18.0f / 26.0f,
           "Crosstransformer finished");
    }

    // now decoder time! If only the end of the segment is needed, drop the
    // rest here: of `first` STFT frames, 1024 samples each, which are 4^(4 - e)
    // steps of the time branch at level e of the encoder.
    const int frames = buffers.nb_stft_frames;
    const int first =
        tail_frames > 0 ? std::max(0, frames - tail_frames) : 0;
    const int time_length[] = {TIME_BRANCH_LEN_0 - first * 256,
                               TIME_BRANCH_LEN_1 - first * 64,
                               TIME_BRANCH_LEN_2 - first * 16,
                               TIME_BRANCH_LEN_3 - first * 4};
    if (first > 0)
    {
        *x[3] = crop(*x[3], 2, first, frames - first);
        *xt[3] = crop(*xt[3], 2, first * 4, time_length[3]);
        for (int e = 0; e < 4; ++e)
        {
            *saved[e] = crop(*saved[e], 2, first, frames - first);
            *savedt[e] = crop(*savedt[e], 2, long(first) * (256 >> (2 * e)),
                              time_length[e]);
        }
    }
    const int start = first * FFT_HOP_SIZE;

    for (int level = 0; level < 4; ++level)
    {
        const int e = 3 - level; // the encoder's level
        parallel_for(2, [&](int branch)
        {
            if (branch == 0)
                demucscpp::apply_freq_decoder(
                    model, level, *x[e], e > 0 ? *x[e - 1] : buffers.x_out,
                    *saved[e]);
            else
                demucscpp::apply_time_decoder(
                    model, level, *xt[e], e > 0 ? *xt[e - 1] : buffers.xt_out,
                    *savedt[e],
                    e > 0 ? time_length[e - 1] : TIME_BRANCH_LEN_IN - start);
        });
        report(20 + 2 * level, "Decoder");
    }

    // The frequency branch's output is a spectrogram for each source (undoing
    // the normalization), the time branch's the waveforms: their sum is the
    // result.
    demucscpp::istft(stft_buf, buffers.x_out, first, std_, mean);
    const int channels = 2 * (model.is_4sources ? 4 : 6);
    const Eigen::MatrixXf &wave = stft_buf.waveforms;
    parallel_chunks(buffers.segment_samples - start, 8192, [&](long from, long to)
    {
        for (int c = 0; c < channels; ++c)
        {
            const float *freq = &wave(buffers.pad, c);
            for (long i = from; i < to; ++i)
                buffers.targets_out(c / 2, c % 2, start + i) =
                    freq[i] + (stdt * buffers.xt_out(0, c, i) + meant);
        }
    });
    cb(current_progress + segment_progress, "Segment done");
}
