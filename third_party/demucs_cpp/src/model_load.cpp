// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: the
// weights come from named tensors (e.g. read from the official safetensors)
// instead of a ggml file, shapes are checked, errors are exceptions, v3 code
// removed. See ../README.md.

#include "model.hpp"
#include <Eigen/Dense>
#include <cstdint>
#include <string>
#include <vector>

using demucscpp::model_load_error;

// forward declaration
static size_t load_single_tensor1d(const Eigen::half *src,
                                   const std::string &name,
                                   Eigen::Tensor1dXf &tensor, int *ne,
                                   int32_t nelements);
static size_t load_single_vector(const Eigen::half *src,
                                 const std::string &name,
                                 Eigen::VectorXf &vector, int *ne,
                                 int32_t nelements);
static size_t load_single_matrix(const Eigen::half *src,
                                 const std::string &name,
                                 Eigen::MatrixXf &matrix, int *ne,
                                 int32_t nelements);
static size_t load_single_tensor3d(const Eigen::half *src,
                                   const std::string &name,
                                   Eigen::Tensor3dXf &tensor, int *ne,
                                   int32_t nelements);
static size_t load_single_tensor4d(const Eigen::half *src,
                                   const std::string &name,
                                   Eigen::Tensor4dXf &tensor, int *ne,
                                   int32_t nelements);

// Number of tensors in the state dict of each model variant.
static const size_t TENSORS_4S = 533;
static const size_t TENSORS_6S = 525;

void demucscpp::load_demucs_model(
    const std::map<std::string, tensor_view> &tensors, int nb_sources,
    struct demucs_model *model)
{
    if (nb_sources == 6)
    {
        model->is_4sources = false;
        // modify a few tensor shapes in the model corresponding to the
        // number of sources
        model->decoder_conv_tr_weight[3] = Eigen::Tensor4dXf(48, 24, 8, 1);
        model->decoder_conv_tr_bias[3] = Eigen::Tensor1dXf(24);
        model->tdecoder_conv_tr_weight[3] = Eigen::Tensor3dXf(48, 12, 8);
        model->tdecoder_conv_tr_bias[3] = Eigen::Tensor1dXf(12);
    }
    else if (nb_sources == 4)
    {
        model->is_4sources = true;
    }
    else
    {
        throw model_load_error("Unsupported number of sources: " +
                               std::to_string(nb_sources));
    }

    model->crosstransformer =
        demucscpp::initialize_crosstransformer(model->is_4sources);

    // we dont need to prepare memory for the weights
    // they come preallocated in the hardcoded model
    size_t n_loaded = 0;

    for (const auto &[name, view] : tensors)
    {
        if (view.shape.size() > 4)
        {
            throw model_load_error("Tensor " + name +
                                   " has more than 4 dimensions");
        }
        int32_t nelements = 1;
        // we are loading up to 4d tensors, so allocate 4 dims
        int32_t ne[4] = {1, 1, 1, 1};
        for (size_t i = 0; i < view.shape.size(); ++i)
        {
            ne[i] = view.shape[i];
            nelements *= ne[i];
        }
        const Eigen::half *src = view.data;

        // match the tensor name to the correct tensor in the model
        size_t loaded_size = 0;

        // 4 Encoders
        for (int i = 0; i < 4; ++i)
        {
            if (name == "encoder." + std::to_string(i) + ".conv.weight")
            {
                loaded_size = load_single_tensor3d(
                    src, name, model->encoder_conv_weight[i], ne, nelements);
            }
            else if (name == "encoder." + std::to_string(i) + ".conv.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->encoder_conv_bias[i], ne, nelements);
            }
            else if (name == "encoder." + std::to_string(i) + ".rewrite.weight")
            {
                loaded_size = load_single_tensor3d(
                    src, name, model->encoder_rewrite_weight[i], ne, nelements);
            }
            else if (name == "encoder." + std::to_string(i) + ".rewrite.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->encoder_rewrite_bias[i], ne, nelements);
            }

            // each sub-dconv is a stack of 2
            for (int j = 0; j < 2; ++j)
            {
                if (name == "encoder." + std::to_string(i) + ".dconv.layers." +
                                std::to_string(j) + ".0.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_0_conv1d_weight[0][0][i][j], ne,
                        nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".0.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name, model->dconv_layers_0_conv1d_bias[0][0][i][j],
                        ne, nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_1_groupnorm_weight[0][0][i][j], ne,
                        nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_1_groupnorm_bias[0][0][i][j], ne,
                        nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_3_conv1d_weight[0][0][i][j], ne,
                        nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name, model->dconv_layers_3_conv1d_bias[0][0][i][j],
                        ne, nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_4_groupnorm_weight[0][0][i][j], ne,
                        nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_4_groupnorm_bias[0][0][i][j], ne,
                        nelements);
                }
                else if (name == "encoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".6.scale")
                {
                    loaded_size = load_single_tensor1d(
                        src, name, model->dconv_layers_6_scale[0][0][i][j], ne,
                        nelements);
                }
            }
        }

        // 4 Decoders
        for (int i = 0; i < 4; ++i)
        {
            if (name == "decoder." + std::to_string(i) + ".conv_tr.weight")
            {
                loaded_size = load_single_tensor4d(
                    src, name, model->decoder_conv_tr_weight[i], ne, nelements);
            }
            else if (name == "decoder." + std::to_string(i) + ".conv_tr.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->decoder_conv_tr_bias[i], ne, nelements);
            }
            else if (name == "decoder." + std::to_string(i) + ".rewrite.weight")
            {
                loaded_size = load_single_tensor4d(
                    src, name, model->decoder_rewrite_weight[i], ne, nelements);
            }
            else if (name == "decoder." + std::to_string(i) + ".rewrite.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->decoder_rewrite_bias[i], ne, nelements);
            }

            // each sub-dconv is a stack of 2
            for (int j = 0; j < 2; ++j)
            {
                int reverse_i = 4 - i - 1;
                if (name == "decoder." + std::to_string(i) + ".dconv.layers." +
                                std::to_string(j) + ".0.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_0_conv1d_weight[0][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".0.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_0_conv1d_bias[0][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_1_groupnorm_weight[0][1][reverse_i]
                                                              [j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model
                            ->dconv_layers_1_groupnorm_bias[0][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_3_conv1d_weight[0][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_3_conv1d_bias[0][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_4_groupnorm_weight[0][1][reverse_i]
                                                              [j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model
                            ->dconv_layers_4_groupnorm_bias[0][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "decoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".6.scale")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_6_scale[0][1][reverse_i][j], ne,
                        nelements);
                }
            }
        }

        // 4 TEncoders
        for (int i = 0; i < 4; ++i)
        {
            if (name == "tencoder." + std::to_string(i) + ".conv.weight")
            {
                loaded_size = load_single_tensor3d(
                    src, name, model->tencoder_conv_weight[i], ne, nelements);
            }
            else if (name == "tencoder." + std::to_string(i) + ".conv.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->tencoder_conv_bias[i], ne, nelements);
            }
            else if (name ==
                     "tencoder." + std::to_string(i) + ".rewrite.weight")
            {
                loaded_size = load_single_tensor3d(
                    src, name, model->tencoder_rewrite_weight[i], ne, nelements);
            }
            else if (name == "tencoder." + std::to_string(i) + ".rewrite.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->tencoder_rewrite_bias[i], ne, nelements);
            }

            // each sub-dconv is a stack of 2
            for (int j = 0; j < 2; ++j)
            {
                if (name == "tencoder." + std::to_string(i) + ".dconv.layers." +
                                std::to_string(j) + ".0.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_0_conv1d_weight[1][0][i][j], ne,
                        nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".0.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name, model->dconv_layers_0_conv1d_bias[1][0][i][j],
                        ne, nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_1_groupnorm_weight[1][0][i][j], ne,
                        nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_1_groupnorm_bias[1][0][i][j], ne,
                        nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_3_conv1d_weight[1][0][i][j], ne,
                        nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name, model->dconv_layers_3_conv1d_bias[1][0][i][j],
                        ne, nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_4_groupnorm_weight[1][0][i][j], ne,
                        nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_4_groupnorm_bias[1][0][i][j], ne,
                        nelements);
                }
                else if (name == "tencoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".6.scale")
                {
                    loaded_size = load_single_tensor1d(
                        src, name, model->dconv_layers_6_scale[1][0][i][j], ne,
                        nelements);
                }
            }
        }

        // 4 TDecoders
        for (int i = 0; i < 4; ++i)
        {
            if (name == "tdecoder." + std::to_string(i) + ".conv_tr.weight")
            {
                loaded_size = load_single_tensor3d(
                    src, name, model->tdecoder_conv_tr_weight[i], ne, nelements);
            }
            else if (name == "tdecoder." + std::to_string(i) + ".conv_tr.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->tdecoder_conv_tr_bias[i], ne, nelements);
            }
            else if (name ==
                     "tdecoder." + std::to_string(i) + ".rewrite.weight")
            {
                loaded_size = load_single_tensor3d(
                    src, name, model->tdecoder_rewrite_weight[i], ne, nelements);
            }
            else if (name == "tdecoder." + std::to_string(i) + ".rewrite.bias")
            {
                loaded_size = load_single_tensor1d(
                    src, name, model->tdecoder_rewrite_bias[i], ne, nelements);
            }

            // each sub-dconv is a stack of 2
            for (int j = 0; j < 2; ++j)
            {
                int reverse_i = 4 - i - 1;
                if (name == "tdecoder." + std::to_string(i) + ".dconv.layers." +
                                std::to_string(j) + ".0.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_0_conv1d_weight[1][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".0.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_0_conv1d_bias[1][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_1_groupnorm_weight[1][1][reverse_i]
                                                              [j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".1.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model
                            ->dconv_layers_1_groupnorm_bias[1][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.weight")
                {
                    loaded_size = load_single_tensor3d(
                        src, name,
                        model->dconv_layers_3_conv1d_weight[1][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".3.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_3_conv1d_bias[1][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.weight")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_4_groupnorm_weight[1][1][reverse_i]
                                                              [j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".4.bias")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model
                            ->dconv_layers_4_groupnorm_bias[1][1][reverse_i][j],
                        ne, nelements);
                }
                else if (name == "tdecoder." + std::to_string(i) +
                                     ".dconv.layers." + std::to_string(j) +
                                     ".6.scale")
                {
                    loaded_size = load_single_tensor1d(
                        src, name,
                        model->dconv_layers_6_scale[1][1][reverse_i][j], ne,
                        nelements);
                }
            }
        }

        if (name == "freq_emb.embedding.weight")
        {
            loaded_size = load_single_matrix(
                src, name, model->freq_emb_embedding_weight, ne, nelements);
        }
        else if ((name == "channel_upsampler.weight") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor3d(
                src, name, ct_4s->channel_upsampler_weight, ne, nelements);
        }
        else if ((name == "channel_upsampler.bias") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor1d(
                src, name, ct_4s->channel_upsampler_bias, ne, nelements);
        }
        else if ((name == "channel_downsampler.weight") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor3d(
                src, name, ct_4s->channel_downsampler_weight, ne, nelements);
        }
        else if ((name == "channel_downsampler.bias") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor1d(
                src, name, ct_4s->channel_downsampler_bias, ne, nelements);
        }
        else if ((name == "channel_upsampler_t.weight") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor3d(
                src, name, ct_4s->channel_upsampler_t_weight, ne, nelements);
        }
        else if ((name == "channel_upsampler_t.bias") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor1d(
                src, name, ct_4s->channel_upsampler_t_bias, ne, nelements);
        }
        else if ((name == "channel_downsampler_t.weight") &&
                 (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor3d(
                src, name, ct_4s->channel_downsampler_t_weight, ne, nelements);
        }
        else if ((name == "channel_downsampler_t.bias") && (model->is_4sources))
        {
            auto *ct_4s = static_cast<demucs_crosstransformer_4s *>(
                model->crosstransformer.get());
            loaded_size = load_single_tensor1d(
                src, name, ct_4s->channel_downsampler_t_bias, ne, nelements);
        }
        else if (name == "crosstransformer.norm_in.weight")
        {
            loaded_size = load_single_tensor1d(
                src, name,
                model->crosstransformer->crosstransformer_norm_in_weight, ne,
                nelements);
        }
        else if (name == "crosstransformer.norm_in.bias")
        {
            loaded_size = load_single_tensor1d(
                src, name, model->crosstransformer->crosstransformer_norm_in_bias,
                ne, nelements);
        }
        else if (name == "crosstransformer.norm_in_t.weight")
        {
            loaded_size = load_single_tensor1d(
                src, name,
                model->crosstransformer->crosstransformer_norm_in_t_weight, ne,
                nelements);
        }
        else if (name == "crosstransformer.norm_in_t.bias")
        {
            loaded_size = load_single_tensor1d(
                src, name,
                model->crosstransformer->crosstransformer_norm_in_t_bias, ne,
                nelements);
        }

        // 5 crosstransformer layers, * 2 for time and frequency
        for (int transformer_layer = 0; transformer_layer < 5;
             ++transformer_layer)
        {
            for (int freq_or_time = 0; freq_or_time < 2; ++freq_or_time)
            {
                std::string suffix = "";
                if (freq_or_time == 1)
                {
                    suffix = "_t";
                }
                suffix += "." + std::to_string(transformer_layer);

                // even indexes are self_attn, odd are cross_attn
                if (transformer_layer % 2 == 0)
                {
                    // even case, 0,2,4 divided by 2 will lead to indexes
                    // 0,1,2 in the Eigen C++ struct member
                    int layer_index = transformer_layer / 2;

                    if (name == "crosstransformer.layers" + suffix +
                                    ".self_attn.in_proj_weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_self_attn_in_proj_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".self_attn.in_proj_bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_self_attn_in_proj_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".self_attn.out_proj.weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_self_attn_out_proj_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".self_attn.out_proj.bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_self_attn_out_proj_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }

                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear1.weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_linear1_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear1.bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_linear1_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear2.weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_linear2_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear2.bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_linear2_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm1.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_norm1_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name ==
                             "crosstransformer.layers" + suffix + ".norm1.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_norm1_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm2.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_norm2_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name ==
                             "crosstransformer.layers" + suffix + ".norm2.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_norm2_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm_out.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_norm_out_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm_out.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_norm_out_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".gamma_1.scale")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_gamma_1_scale
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".gamma_2.scale")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_my_layers_gamma_2_scale
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                }

                // even indexes are self_attn, odd are cross_attn
                else if (transformer_layer % 2 == 1)
                {
                    // odd case, ({1,3}-1)/2 maps to 0,1 in the Eigen struct
                    int layer_index = (transformer_layer - 1) / 2;

                    if (name == "crosstransformer.layers" + suffix +
                                    ".cross_attn.in_proj_weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_cross_attn_in_proj_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".cross_attn.in_proj_bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_cross_attn_in_proj_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".cross_attn.out_proj.weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_cross_attn_out_proj_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".cross_attn.out_proj.bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_cross_attn_out_proj_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear1.weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_linear1_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear1.bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_linear1_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear2.weight")
                    {
                        loaded_size = load_single_matrix(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_linear2_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".linear2.bias")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_linear2_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm1.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm1_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name ==
                             "crosstransformer.layers" + suffix + ".norm1.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm1_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm2.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm2_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name ==
                             "crosstransformer.layers" + suffix + ".norm2.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm2_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm3.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm3_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name ==
                             "crosstransformer.layers" + suffix + ".norm3.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm3_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm_out.weight")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm_out_weight
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".norm_out.bias")
                    {
                        loaded_size = load_single_tensor1d(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_norm_out_bias
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".gamma_1.scale")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_gamma_1_scale
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                    else if (name == "crosstransformer.layers" + suffix +
                                         ".gamma_2.scale")
                    {
                        loaded_size = load_single_vector(
                            src, name,
                            model->crosstransformer
                                ->crosstransformer_cross_layers_gamma_2_scale
                                    [freq_or_time][layer_index],
                            ne, nelements);
                    }
                }
            }
        }

        if (loaded_size == 0)
        {
            throw model_load_error("Unexpected tensor in the model weights: " +
                                   name);
        }
        n_loaded++;
    }

    const size_t expected = model->is_4sources ? TENSORS_4S : TENSORS_6S;
    if (n_loaded != expected)
    {
        throw model_load_error(
            "Incomplete model weights: " + std::to_string(n_loaded) + " of " +
            std::to_string(expected) + " tensors");
    }
}

// The helpers below copy one row-major float16 tensor of shape `ne` into a
// float Eigen object, after checking that every dimension matches (a tensor
// with the right number of elements but another shape is an error).

[[noreturn]] static void shape_error(const std::string &name, const int *ne,
                                     const std::vector<long> &dims)
{
    std::string msg = "Tensor " + name + " has shape [";
    for (int i = 0; i < 4; ++i)
    {
        msg += (i ? ", " : "") + std::to_string(ne[i]);
    }
    msg += "], expected [";
    for (size_t i = 0; i < dims.size(); ++i)
    {
        msg += (i ? ", " : "") + std::to_string(dims[i]);
    }
    throw model_load_error(msg + "]");
}

static void check_shape(const std::string &name, const int *ne,
                        const std::vector<long> &dims)
{
    for (int i = 0; i < 4; ++i)
    {
        long expected = i < (int)dims.size() ? dims[i] : 1;
        if (ne[i] != expected)
        {
            shape_error(name, ne, dims);
        }
    }
}

static size_t load_single_matrix(const Eigen::half *src,
                                 const std::string &name,
                                 Eigen::MatrixXf &matrix, int *ne,
                                 int32_t nelements)
{
    check_shape(name, ne, {(long)matrix.rows(), (long)matrix.cols()});
    for (int i = 0; i < ne[0]; i++)
    {
        for (int j = 0; j < ne[1]; j++)
        {
            matrix(i, j) = static_cast<float>(src[(size_t)i * ne[1] + j]);
        }
    }
    return nelements * sizeof(Eigen::half);
}

static size_t load_single_tensor3d(const Eigen::half *src,
                                   const std::string &name,
                                   Eigen::Tensor3dXf &tensor, int *ne,
                                   int32_t nelements)
{
    check_shape(name, ne,
                {(long)tensor.dimension(0), (long)tensor.dimension(1),
                 (long)tensor.dimension(2)});
    for (int i = 0; i < ne[0]; ++i)
    {
        for (int j = 0; j < ne[1]; ++j)
        {
            for (int k = 0; k < ne[2]; ++k)
            {
                tensor(i, j, k) = static_cast<float>(
                    src[((size_t)i * ne[1] + j) * ne[2] + k]);
            }
        }
    }
    return nelements * sizeof(Eigen::half);
}

static size_t load_single_tensor4d(const Eigen::half *src,
                                   const std::string &name,
                                   Eigen::Tensor4dXf &tensor, int *ne,
                                   int32_t nelements)
{
    check_shape(name, ne,
                {(long)tensor.dimension(0), (long)tensor.dimension(1),
                 (long)tensor.dimension(2), (long)tensor.dimension(3)});
    for (int i = 0; i < ne[0]; ++i)
    {
        for (int j = 0; j < ne[1]; ++j)
        {
            for (int k = 0; k < ne[2]; ++k)
            {
                for (int l = 0; l < ne[3]; ++l)
                {
                    tensor(i, j, k, l) = static_cast<float>(
                        src[(((size_t)i * ne[1] + j) * ne[2] + k) * ne[3] + l]);
                }
            }
        }
    }
    return nelements * sizeof(Eigen::half);
}

static size_t load_single_tensor1d(const Eigen::half *src,
                                   const std::string &name,
                                   Eigen::Tensor1dXf &tensor, int *ne,
                                   int32_t nelements)
{
    check_shape(name, ne, {(long)tensor.dimension(0)});
    for (int i = 0; i < ne[0]; ++i)
    {
        tensor(i) = static_cast<float>(src[i]);
    }
    return nelements * sizeof(Eigen::half);
}

static size_t load_single_vector(const Eigen::half *src,
                                 const std::string &name,
                                 Eigen::VectorXf &vector, int *ne,
                                 int32_t nelements)
{
    check_shape(name, ne, {(long)vector.size()});
    for (int i = 0; i < ne[0]; ++i)
    {
        vector(i) = static_cast<float>(src[i]);
    }
    return nelements * sizeof(Eigen::half);
}
