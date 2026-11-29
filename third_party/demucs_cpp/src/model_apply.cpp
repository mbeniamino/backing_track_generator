// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: v3 code
// removed, segments processed in parallel, seeded time shift, DC offset shared
// out between the sources, no console output. See ../README.md.

#include "dsp.hpp"
#include "model.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

static std::tuple<int, int>
symmetric_zero_padding(Eigen::MatrixXf &padded, const Eigen::MatrixXf &original,
                       int total_padding)
{
    int left_padding = std::floor((float)total_padding / 2.0f);
    int right_padding = total_padding - left_padding;

    int N = original.cols(); // The original number of columns

    // Copy the original mix into the middle of padded_mix
    padded.block(0, left_padding, 2, N) = original;

    // Zero padding on the left
    padded.block(0, 0, 2, left_padding) =
        Eigen::MatrixXf::Zero(2, left_padding);

    // Zero padding on the right
    padded.block(0, N + left_padding, 2, right_padding) =
        Eigen::MatrixXf::Zero(2, right_padding);

    // return left, right padding as tuple
    return std::make_tuple(left_padding, right_padding);
}

// forward declaration of inner fns
static Eigen::Tensor3dXf
shift_inference(const struct demucscpp::demucs_model &model,
                Eigen::MatrixXf &full_audio, demucscpp::ProgressCallback cb,
                const demucscpp::inference_options &options);

static Eigen::Tensor3dXf
split_inference(const struct demucscpp::demucs_model &model,
                Eigen::MatrixXf &full_audio, demucscpp::ProgressCallback cb,
                const demucscpp::inference_options &options);

static void segment_inference(const struct demucscpp::demucs_model &model,
                              const Eigen::MatrixXf &full_audio, int offset,
                              int chunk_length, int segment_samples,
                              struct demucscpp::demucs_segment_buffers &buffers,
                              struct demucscpp::stft_buffers &stft_buf,
                              demucscpp::ProgressCallback cb);

Eigen::Tensor3dXf
demucscpp::demucs_inference(const struct demucs_model &model,
                            const Eigen::MatrixXf &audio, ProgressCallback cb,
                            const inference_options &options)
{
    // working copy to modify
    Eigen::MatrixXf full_audio = audio;

    // first, normalize the audio to mean and std
    // ref = wav.mean(0)
    // wav = (wav - ref.mean()) / ref.std()
    Eigen::VectorXf ref_mean_0 = full_audio.colwise().mean();

    float ref_mean = ref_mean_0.mean();
    float ref_std = std::sqrt((ref_mean_0.array() - ref_mean).square().sum() /
                              (ref_mean_0.size() - 1));
    if (!(ref_std > 0.0f))
    {
        ref_std = 1.0f; // silent input: avoid dividing by zero
    }

    // Normalize the audio
    full_audio = ((full_audio.array() - ref_mean) / ref_std).matrix();

    Eigen::Tensor3dXf waveform_outputs =
        shift_inference(model, full_audio, cb, options);

    // Undo the normalization. The mix's DC offset is shared out between the
    // sources (instead of added to each of them), so that they still sum to
    // the mix.
    int nb_out_sources = model.is_4sources ? 4 : 6;
    waveform_outputs =
        (waveform_outputs * ref_std).eval() + ref_mean / (float)nb_out_sources;

    return waveform_outputs;
}

static Eigen::Tensor3dXf
shift_inference(const struct demucscpp::demucs_model &model,
                Eigen::MatrixXf &full_audio, demucscpp::ProgressCallback cb,
                const demucscpp::inference_options &options)
{
    // first, apply shifts for time invariance
    // we simply only support shift=1, the demucs default
    // shifts (int): if > 0, will shift in time `mix` by a random amount between
    // 0 and 0.5 sec
    //     and apply the oppositve shift to the output. This is repeated
    //     `shifts` time and all predictions are averaged. This effectively
    //     makes the model time equivariant and improves SDR by up to 0.2
    //     points.
    int max_shift =
        (int)(demucscpp::MAX_SHIFT_SECS * demucscpp::SUPPORTED_SAMPLE_RATE);

    int length = full_audio.cols();

    Eigen::MatrixXf padded_mix(2, length + 2 * max_shift);

    symmetric_zero_padding(padded_mix, full_audio, 2 * max_shift);

    // Seeded, so that a separation can be reproduced.
    int offset = options.shift_offset;
    if (offset < 0 || offset >= max_shift)
    {
        std::mt19937 rng(options.seed);
        offset = std::uniform_int_distribution<int>(0, max_shift - 1)(rng);
    }

    Eigen::MatrixXf shifted_audio =
        padded_mix.block(0, offset, 2, length + max_shift - offset);

    Eigen::Tensor3dXf waveform_outputs =
        split_inference(model, shifted_audio, cb, options);

    int nb_out_sources = model.is_4sources ? 4 : 6;

    // trim the output to the original length
    // waveform_outputs = waveform_outputs[..., max_shift:max_shift + length]
    Eigen::Tensor3dXf trimmed_waveform_outputs =
        waveform_outputs
            .reshape(Eigen::array<int, 3>(
                {nb_out_sources, 2,
                 static_cast<int>(waveform_outputs.dimension(2))}))
            .slice(Eigen::array<int, 3>({0, 0, max_shift - offset}),
                   Eigen::array<int, 3>({nb_out_sources, 2, length}));

    return trimmed_waveform_outputs;
}

static Eigen::Tensor3dXf
split_inference(const struct demucscpp::demucs_model &model,
                Eigen::MatrixXf &full_audio, demucscpp::ProgressCallback cb,
                const demucscpp::inference_options &options)
{
    // calculate segment in samples
    int segment_samples =
        (int)(demucscpp::SEGMENT_LEN_SECS * demucscpp::SUPPORTED_SAMPLE_RATE);

    int nb_out_sources = model.is_4sources ? 4 : 6;

    // next, use splits with weighted transition and overlap
    // split (bool): if True, the input will be broken down in 8 seconds
    // extracts
    //     and predictions will be performed individually on each and
    //     concatenated. Useful for model with large memory footprint like
    //     Tasnet.

    int stride_samples = (int)((1 - demucscpp::OVERLAP) * segment_samples);

    int length = full_audio.cols();

    // create an output tensor of zeros for the source waveforms
    Eigen::Tensor3dXf out = Eigen::Tensor3dXf(nb_out_sources, 2, length);
    out.setZero();

    // create weight tensor
    Eigen::VectorXf weight(segment_samples);
    weight.setZero();

    weight.head(segment_samples / 2) =
        Eigen::VectorXf::LinSpaced(segment_samples / 2, 1, segment_samples / 2);
    weight.tail(segment_samples / 2) =
        weight.head(segment_samples / 2).reverse();
    weight /= weight.maxCoeff();
    weight = weight.array().pow(demucscpp::TRANSITION_POWER);

    Eigen::VectorXf sum_weight(length);
    sum_weight.setZero();

    std::vector<int> offsets;
    for (int offset = 0; offset < length; offset += stride_samples)
    {
        offsets.push_back(offset);
    }
    const int total_chunks = (int)offsets.size();

    // The segments are independent: each worker takes the next one, with
    // its own buffers, and adds its weighted output into `out`. A sample is
    // covered by at most two segments, and float addition is commutative, so
    // the result doesn't depend on the order in which segments finish (this
    // file is compiled without FMA contraction, which would break that).
    const int nb_workers =
        std::max(1, std::min(options.threads, total_chunks));

    std::mutex mutex; // guards out, sum_weight, chunk_progress, cb, error
    std::vector<float> chunk_progress(total_chunks, 0.0f);
    std::atomic<int> next_chunk{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;

    auto worker = [&]()
    {
        try
        {
            struct demucscpp::demucs_segment_buffers buffers(2, segment_samples,
                                                             nb_out_sources);
            struct demucscpp::stft_buffers stft_buf(
                buffers.padded_segment_samples);

            for (;;)
            {
                int c = next_chunk.fetch_add(1);
                if (c >= total_chunks || failed.load())
                {
                    return;
                }
                int offset = offsets[c];

                // per-segment progress in [0, 1] -> overall progress
                demucscpp::ProgressCallback segment_cb =
                    [&, c](float fraction, const std::string &message)
                {
                    if (failed.load())
                    {
                        throw demucscpp::inference_aborted();
                    }
                    std::lock_guard<std::mutex> lock(mutex);
                    chunk_progress[c] = std::clamp(fraction, 0.0f, 1.0f);
                    float total = 0.0f;
                    for (float p : chunk_progress)
                    {
                        total += p;
                    }
                    cb(total / (float)total_chunks, message);
                };

                int chunk_length = std::min(segment_samples, length - offset);
                segment_inference(model, full_audio, offset, chunk_length,
                                  segment_samples, buffers, stft_buf,
                                  segment_cb);

                // out[..., offset:offset + segment] += weight[:chunk_length] *
                // chunk_out, with chunk_out = targets_out center-trimmed
                int left_padding = (segment_samples - chunk_length) / 2;
                std::lock_guard<std::mutex> lock(mutex);
                for (int i = 0; i < nb_out_sources; ++i)
                {
                    for (int j = 0; j < 2; ++j)
                    {
                        for (int k = 0; k < chunk_length; ++k)
                        {
                            out(i, j, offset + k) +=
                                weight(k) *
                                buffers.targets_out(i, j, k + left_padding);
                        }
                    }
                }
                for (int k = 0; k < chunk_length; ++k)
                {
                    sum_weight(offset + k) += weight(k);
                }
            }
        }
        catch (const demucscpp::inference_aborted &)
        {
            // another worker failed (or the caller cancelled): stop quietly
            failed.store(true);
        }
        catch (...)
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error)
            {
                error = std::current_exception();
            }
            failed.store(true);
        }
    };

    if (nb_workers == 1)
    {
        worker();
    }
    else
    {
        std::vector<std::thread> threads;
        for (int i = 0; i < nb_workers; ++i)
        {
            threads.emplace_back(worker);
        }
        for (auto &thread : threads)
        {
            thread.join();
        }
    }
    if (error)
    {
        std::rethrow_exception(error);
    }
    if (failed.load())
    {
        throw demucscpp::inference_aborted();
    }

    for (int i = 0; i < nb_out_sources; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int k = 0; k < length; ++k)
            {
                out(i, j, k) /= sum_weight[k];
            }
        }
    }
    return out;
}

static void segment_inference(const struct demucscpp::demucs_model &model,
                              const Eigen::MatrixXf &full_audio, int offset,
                              int chunk_length, int segment_samples,
                              struct demucscpp::demucs_segment_buffers &buffers,
                              struct demucscpp::stft_buffers &stft_buf,
                              demucscpp::ProgressCallback cb)
{
    // The model always sees a whole segment, centred on the chunk. Like
    // PyTorch Demucs (TensorChunk.padded), a chunk shorter than a segment (the
    // last one) is padded with the audio around it where there is some, and
    // with zeros past the ends (upstream demucs.cpp padded with zeros only).
    const int length = full_audio.cols();
    const int start = offset - (segment_samples - chunk_length) / 2;
    const int first = std::max(0, start);
    const int last = std::min(length, start + segment_samples);
    buffers.mix.setZero();
    buffers.mix.block(0, first - start, 2, last - first) =
        full_audio.block(0, first, 2, last - first);

    // apply demucs inference; the result is in buffers.targets_out
    demucscpp::model_inference(model, buffers, stft_buf, cb, 0.0f, 1.0f);
}
