// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: errors are exceptions instead of exit().
// See ../README.md.

#include "crosstransformer.hpp"
#include <stdexcept>
#include "profile.hpp"
#include "layers.hpp"
#include "model.hpp"
#include "team.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>

static Eigen::Tensor3dXf create_2d_sin_embedding(int d_model, int height,
                                                 int width,
                                                 float max_period = 10000.0)
{
    if (d_model % 4 != 0)
    {
        throw std::invalid_argument(
            "Cannot use sin/cos positional encoding with odd dimension");
    }

    Eigen::Tensor3dXf pe(d_model, height, width);
    d_model /= 2;
    Eigen::ArrayXf div_term =
        Eigen::exp(Eigen::ArrayXf::LinSpaced(d_model / 2, 0, d_model - 2) *
                   (-std::log(max_period) / d_model));

    for (int i = 0; i < width; ++i)
    {
        for (int j = 0; j < d_model / 2; ++j)
        {
            float val_w = i * div_term(j);
            pe.slice(Eigen::array<int, 3>({j * 2, 0, i}),
                     Eigen::array<int, 3>({1, height, 1}))
                .setConstant(std::sin(val_w));
            pe.slice(Eigen::array<int, 3>({j * 2 + 1, 0, i}),
                     Eigen::array<int, 3>({1, height, 1}))
                .setConstant(std::cos(val_w));
        }
    }

    for (int i = 0; i < height; ++i)
    {
        for (int j = 0; j < d_model / 2; ++j)
        {
            float val_h = i * div_term(j);
            pe.slice(Eigen::array<int, 3>({d_model + j * 2, i, 0}),
                     Eigen::array<int, 3>({1, 1, width}))
                .setConstant(std::sin(val_h));
            pe.slice(Eigen::array<int, 3>({d_model + j * 2 + 1, i, 0}),
                     Eigen::array<int, 3>({1, 1, width}))
                .setConstant(std::cos(val_h));
        }
    }

    return pe;
}

static Eigen::Tensor3dXf create_sin_embedding(int length, int dim,
                                              int shift = 0,
                                              float max_period = 10000.0f)
{
    Eigen::Tensor3dXf pos_emb(1, length, dim);
    int half_dim = dim / 2;
    Eigen::ArrayXf div_term =
        Eigen::ArrayXf::LinSpaced(half_dim, 0, half_dim - 1) / (half_dim - 1);

    for (int t = 0; t < length; ++t)
    {
        float position = static_cast<float>(t) + shift;
        for (int i = 0; i < half_dim; ++i)
        {
            float phase = position / std::pow(max_period, div_term(i));
            pos_emb(0, t, i) = std::cos(phase); // assign to first half
            pos_emb(0, t, i + half_dim) =
                std::sin(phase); // assign to second half
        }
    }

    return pos_emb;
}

static void
my_transformer_encoder_layer(const struct demucscpp::demucs_model &model,
                             Eigen::Tensor3dXf &x, int freq_or_time,
                             int weight_idx, float eps = 1e-5)
{
    DEMUCS_PROFILE_SCOPE("my_transformer_encoder_layer");
    demucscpp::common_encoder_layer(
        x, // pass x as q
        x, // pass x as k
        model.crosstransformer
            ->crosstransformer_my_layers_norm1_weight[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm1_bias[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm1_weight[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm1_bias[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_self_attn_in_proj_weight[freq_or_time]
                                                                 [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_self_attn_in_proj_bias[freq_or_time]
                                                               [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_self_attn_out_proj_weight[freq_or_time]
                                                                  [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_self_attn_out_proj_bias[freq_or_time]
                                                                [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_gamma_1_scale[freq_or_time]
                                                      [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm2_weight[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm2_bias[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_linear1_weight[freq_or_time]
                                                       [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_linear1_bias[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_linear2_weight[freq_or_time]
                                                       [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_linear2_bias[freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_gamma_2_scale[freq_or_time]
                                                      [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm_out_weight[freq_or_time]
                                                        [weight_idx],
        model.crosstransformer
            ->crosstransformer_my_layers_norm_out_bias[freq_or_time]
                                                      [weight_idx],
        8, // num_heads
        eps,
        true); // define self_attention = true to skip norm2 recalculation
}

static void
cross_transformer_encoder_layer(const struct demucscpp::demucs_model &model,
                                Eigen::Tensor3dXf &q,       // q = x = frequency
                                const Eigen::Tensor3dXf &k, // k = xt = time
                                int freq_or_time, int weight_idx,
                                float eps = 1e-5)
{
    DEMUCS_PROFILE_SCOPE("cross_transformer_encoder_layer");
    demucscpp::common_encoder_layer(
        q, k,
        model.crosstransformer
            ->crosstransformer_cross_layers_norm1_weight[freq_or_time]
                                                        [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm1_bias[freq_or_time]
                                                      [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm2_weight[freq_or_time]
                                                        [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm2_bias[freq_or_time]
                                                      [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_cross_attn_in_proj_weight
                [freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_cross_attn_in_proj_bias
                [freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_cross_attn_out_proj_weight
                [freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_cross_attn_out_proj_bias
                [freq_or_time][weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_gamma_1_scale[freq_or_time]
                                                         [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm3_weight[freq_or_time]
                                                        [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm3_bias[freq_or_time]
                                                      [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_linear1_weight[freq_or_time]
                                                          [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_linear1_bias[freq_or_time]
                                                        [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_linear2_weight[freq_or_time]
                                                          [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_linear2_bias[freq_or_time]
                                                        [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_gamma_2_scale[freq_or_time]
                                                         [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm_out_weight[freq_or_time]
                                                           [weight_idx],
        model.crosstransformer
            ->crosstransformer_cross_layers_norm_out_bias[freq_or_time]
                                                         [weight_idx],
        8, // num_heads
        eps);
}

void demucscpp::apply_crosstransformer(
    const struct demucscpp::demucs_model &model,
    Eigen::Tensor3dXf &x,  // frequency branch
    Eigen::Tensor3dXf &xt, // time branch
    demucscpp::ProgressCallback cb, float current_progress,
    float segment_progress)
{
    DEMUCS_PROFILE_SCOPE("apply_crosstransformer");
    const auto report = [&](int step, const char *message)
    { cb(current_progress + segment_progress * step / 26.0f, message); };
    report(8, "Applying crosstransformer");

    const auto &ct = *model.crosstransformer;
    const float eps = 1e-5;

    // The two branches are independent within each layer, so they are
    // processed at the same time.
    parallel_for(2, [&](int branch)
    {
        if (branch == 0)
        {
            // x = rearrange(x, "b c fr t1 -> b (t1 fr) c")
            const int C = x.dimension(0), Fr = x.dimension(1), T1 = x.dimension(2);
            Eigen::Tensor3dXf pos = create_2d_sin_embedding(C, Fr, T1);
            pos.resize(1, C, Fr * T1); // same size: keeps the data
            x.resize(1, C, Fr * T1);
            x = demucscpp::layer_norm(demucscpp::permute(x, 0, 2, 1),
                                      ct.crosstransformer_norm_in_weight,
                                      ct.crosstransformer_norm_in_bias, eps);
            demucscpp::add_to(x, demucscpp::permute(pos, 0, 2, 1));
        }
        else
        {
            // (B, C, T2) = xt.shape
            const int C = xt.dimension(1), T2 = xt.dimension(2);
            xt = demucscpp::layer_norm(demucscpp::permute(xt, 0, 2, 1),
                                       ct.crosstransformer_norm_in_t_weight,
                                       ct.crosstransformer_norm_in_t_bias, eps);
            demucscpp::add_to(xt, create_sin_embedding(T2, C));
        }
    });
    report(8, "Crosstransformer: norm + pos_embed");

    // Layers 0, 2 and 4 are self-attention, 1 and 3 cross-attention; each kind
    // has its own array of weights.
    for (int layer = 0; layer < 5; ++layer)
    {
        if (layer % 2 == 0)
        {
            parallel_for(2, [&](int branch)
            {
                my_transformer_encoder_layer(model, branch == 0 ? x : xt, branch,
                                             layer / 2);
            });
        }
        else
        {
            // each branch sees the other as it was before this layer
            const Eigen::Tensor3dXf old_x = x, old_xt = xt;
            parallel_for(2, [&](int branch)
            {
                cross_transformer_encoder_layer(model, branch == 0 ? x : xt,
                                                branch == 0 ? old_xt : old_x,
                                                branch, layer / 2);
            });
        }
        report(10 + 2 * layer, "Crosstransformer: layer");
    }

    // back to (B, C, T)
    x = demucscpp::permute(x, 0, 2, 1);
    xt = demucscpp::permute(xt, 0, 2, 1);
}
