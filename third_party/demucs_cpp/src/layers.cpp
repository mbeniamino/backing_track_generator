// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: v3 code
// removed; errors are exceptions instead of exit(); faster norms, GLU and
// attention. See ../README.md.

#include "layers.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <cmath>
#include "profile.hpp"
#include "conv.hpp"
#include "model.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

// Normalisation kernels (rewritten for speed: one sweep over the data in
// memory order per pass, double accumulators, no temporary slices).
// Variances are biased (divided by n), as in PyTorch's GroupNorm/LayerNorm.

static inline float gelu_exact(float v)
{
    return 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f));
}

// x: (A, C, W), column-major (A varies fastest). Normalises each (a, group of
// C / num_groups channels) over the group's channels and all of W, then
// applies the per-channel affine transform (and GELU).
static Eigen::Tensor3dXf group_norm_impl(const Eigen::Tensor3dXf &x,
                                         const Eigen::Tensor1dXf &weight,
                                         const Eigen::Tensor1dXf &bias,
                                         int num_groups, float eps, bool gelu)
{
    const int A = x.dimension(0);
    const int C = x.dimension(1);
    const int W = x.dimension(2);
    const int group_size = C / num_groups;
    const double n = double(group_size) * W;

    std::vector<double> sum(size_t(A) * num_groups, 0.0);
    std::vector<double> sum2(size_t(A) * num_groups, 0.0);
    const float *px = x.data();

    // one pass for both statistics; double accumulators keep
    // E[x^2] - E[x]^2 accurate at these sizes
    for (int w = 0; w < W; ++w)
        for (int c = 0; c < C; ++c)
        {
            const float *row = px + size_t(A) * (c + size_t(C) * w);
            double *s1 = sum.data() + size_t(A) * (c / group_size);
            double *s2 = sum2.data() + size_t(A) * (c / group_size);
            for (int a = 0; a < A; ++a)
            {
                const double v = row[a];
                s1[a] += v;
                s2[a] += v * v;
            }
        }
    std::vector<double> mean(sum.size()), m2(sum.size());
    for (size_t k = 0; k < sum.size(); ++k)
    {
        mean[k] = sum[k] / n;
        m2[k] = std::max(0.0, sum2[k] - sum[k] * mean[k]); // n * variance
    }

    std::vector<float> mu_f(mean.size()), inv(mean.size());
    for (size_t k = 0; k < mean.size(); ++k)
    {
        mu_f[k] = float(mean[k]);
        inv[k] = float(1.0 / std::sqrt(m2[k] / n + eps));
    }

    Eigen::Tensor3dXf y_out(A, C, W);
    float *py = y_out.data();
    for (int w = 0; w < W; ++w)
        for (int c = 0; c < C; ++c)
        {
            const size_t off = size_t(A) * (c + size_t(C) * w);
            const float *mu = mu_f.data() + size_t(A) * (c / group_size);
            const float *iv = inv.data() + size_t(A) * (c / group_size);
            const float wc = weight(c), bc = bias(c);
            if (gelu)
                for (int a = 0; a < A; ++a)
                    py[off + a] = gelu_exact((px[off + a] - mu[a]) * iv[a] * wc + bc);
            else
                for (int a = 0; a < A; ++a)
                    py[off + a] = (px[off + a] - mu[a]) * iv[a] * wc + bc;
        }
    return y_out;
}

Eigen::Tensor3dXf demucscpp::group_norm(const Eigen::Tensor3dXf &x,
                                        const Eigen::Tensor1dXf &weight,
                                        const Eigen::Tensor1dXf &b,
                                        int num_groups, float eps)
{
    DEMUCS_PROFILE_SCOPE("group_norm");
    return group_norm_impl(x, weight, b, num_groups, eps, false);
}

Eigen::Tensor3dXf
demucscpp::group_norm_fused_gelu(const Eigen::Tensor3dXf &x,
                                 const Eigen::Tensor1dXf &weight,
                                 const Eigen::Tensor1dXf &bias, float eps)
{
    DEMUCS_PROFILE_SCOPE("group_norm_fused_gelu");
    // num_groups is always 1 here
    return group_norm_impl(x, weight, bias, 1, eps, true);
}

Eigen::Tensor3dXf demucscpp::glu(const Eigen::Tensor3dXf &x, const int dim)
{
    DEMUCS_PROFILE_SCOPE("glu");
    if (x.dimension(dim) % 2 != 0)
    {
        throw std::invalid_argument(
            "glu: dimension size must be evenly divisible by 2");
    }
    // first half * sigmoid(second half) along `dim`. In memory (column-major)
    // x is `outer` blocks of [first half | second half], each half `inner`
    // * dim/2 contiguous floats. (Rewritten for speed: vectorised.)
    long inner = 1, outer = 1;
    for (int i = 0; i < dim; ++i)
        inner *= x.dimension(i);
    for (int i = dim + 1; i < 3; ++i)
        outer *= x.dimension(i);
    const long half = inner * (x.dimension(dim) / 2);

    Eigen::array<Eigen::Index, 3> dims = x.dimensions();
    dims[dim] /= 2;
    Eigen::Tensor3dXf y(dims);
    for (long o = 0; o < outer; ++o)
    {
        Eigen::Map<const Eigen::ArrayXf> first(x.data() + 2 * half * o, half);
        Eigen::Map<const Eigen::ArrayXf> second(x.data() + 2 * half * o + half,
                                                half);
        Eigen::Map<Eigen::ArrayXf>(y.data() + half * o, half) =
            first / (1.0f + (-second).exp());
    }
    return y;
}

Eigen::Tensor3dXf demucscpp::layer_norm(const Eigen::Tensor3dXf &x,
                                        const Eigen::Tensor1dXf &weight,
                                        const Eigen::Tensor1dXf &bias,
                                        float eps)
{
    DEMUCS_PROFILE_SCOPE("layer_norm");
    // x: (A, C, W); normalises each (a, c) over W, affine transform indexed by w.
    const int A = x.dimension(0);
    const int C = x.dimension(1);
    const int W = x.dimension(2);
    const size_t AC = size_t(A) * C;
    const float *px = x.data();

    std::vector<double> mean(AC, 0.0), m2(AC, 0.0);
    for (int w = 0; w < W; ++w)
    {
        const float *row = px + AC * w;
        for (size_t k = 0; k < AC; ++k)
            mean[k] += row[k];
    }
    for (double &m : mean)
        m /= W;
    for (int w = 0; w < W; ++w)
    {
        const float *row = px + AC * w;
        for (size_t k = 0; k < AC; ++k)
        {
            const double d = row[k] - mean[k];
            m2[k] += d * d;
        }
    }
    std::vector<float> mu(AC), inv(AC);
    for (size_t k = 0; k < AC; ++k)
    {
        mu[k] = float(mean[k]);
        inv[k] = float(1.0 / std::sqrt(m2[k] / W + eps));
    }

    Eigen::Tensor3dXf y_out(A, C, W);
    float *py = y_out.data();
    for (int w = 0; w < W; ++w)
    {
        const float ww = weight(w), bw = bias(w);
        const float *row = px + AC * w;
        float *out = py + AC * w;
        for (size_t k = 0; k < AC; ++k)
            out[k] = (row[k] - mu[k]) * inv[k] * ww + bw;
    }
    return y_out;
}

void demucscpp::apply_dconv(const struct demucscpp::demucs_model &model,
                            Eigen::Tensor3dXf &y, int freq_idx, int encdec_idx,
                            int layer_idx, int mid_crop)
{
    DEMUCS_PROFILE_SCOPE("apply_dconv");
    // store another copy of y to sum back later
    Eigen::Tensor3dXf y_copy = y;

    // now dconv time

    switch (layer_idx)
    {
    case 0:
        y = demucscpp::conv1d<48, 6, 3, 1, 1, 1>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    case 1:
        y = demucscpp::conv1d<96, 12, 3, 1, 1, 1>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    case 2:
        y = demucscpp::conv1d<192, 24, 3, 1, 1, 1>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    case 3:
        y = demucscpp::conv1d<384, 48, 3, 1, 1, 1>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    };

    y = demucscpp::group_norm_fused_gelu(
        y,
        model.dconv_layers_1_groupnorm_weight[freq_idx][encdec_idx][layer_idx]
                                             [0],
        model.dconv_layers_1_groupnorm_bias[freq_idx][encdec_idx][layer_idx][0],
        1e-05);

    switch (layer_idx)
    {
    case 0:
        y = demucscpp::conv1d<6, 96, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    case 1:
        y = demucscpp::conv1d<12, 192, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    case 2:
        y = demucscpp::conv1d<24, 384, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    case 3:
        y = demucscpp::conv1d<48, 768, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [0],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [0]);
        break;
    };

    y = demucscpp::group_norm(
        y,
        model.dconv_layers_4_groupnorm_weight[freq_idx][encdec_idx][layer_idx]
                                             [0],
        model.dconv_layers_4_groupnorm_bias[freq_idx][encdec_idx][layer_idx][0],
        1, 1e-05);

    y = demucscpp::glu(y, 1);

    y = demucscpp::layer_scale(
        y, model.dconv_layers_6_scale[freq_idx][encdec_idx][layer_idx][0]);

    // now we add y to itself
    y = y + y_copy;

    // store another copy of y to sum back later
    y_copy = y;

    // NEXT ENTIRE SUBSEQUENCE OF DCONV WITH SLIGHTLY DIFFERENT PARAMS

    // Conv1d(48, 6, kernel_size=(3,), stride=(1,), padding=(2,), dilation=(2,))
    switch (layer_idx)
    {
    case 0:
        y = demucscpp::conv1d<48, 6, 3, 1, 2, 2>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    case 1:
        y = demucscpp::conv1d<96, 12, 3, 1, 2, 2>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    case 2:
        y = demucscpp::conv1d<192, 24, 3, 1, 2, 2>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    case 3:
        y = demucscpp::conv1d<384, 48, 3, 1, 2, 2>(
            y,
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    };

    Eigen::Tensor3dXf y_cropped =
        y.slice(Eigen::array<Eigen::Index, 3>({0, 0, 0}),
                Eigen::array<Eigen::Index, 3>(
                    {y.dimension(0), y.dimension(1), mid_crop}));

    y = y_cropped;

    y = demucscpp::group_norm_fused_gelu(
        y,
        model.dconv_layers_1_groupnorm_weight[freq_idx][encdec_idx][layer_idx]
                                             [1],
        model.dconv_layers_1_groupnorm_bias[freq_idx][encdec_idx][layer_idx][1],
        1e-05);

    // Conv1d(6, 96, kernel_size=(1,), stride=(1,))
    switch (layer_idx)
    {
    case 0:
        y = demucscpp::conv1d<6, 96, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    case 1:
        y = demucscpp::conv1d<12, 192, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    case 2:
        y = demucscpp::conv1d<24, 384, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    case 3:
        y = demucscpp::conv1d<48, 768, 1, 1, 0, 1>(
            y,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx]
                                              [1],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx]
                                            [1]);
        break;
    };

    y = demucscpp::group_norm(
        y,
        model.dconv_layers_4_groupnorm_weight[freq_idx][encdec_idx][layer_idx]
                                             [1],
        model.dconv_layers_4_groupnorm_bias[freq_idx][encdec_idx][layer_idx][1],
        1, 1e-05);

    y = demucscpp::glu(y, 1);
    y = demucscpp::layer_scale(
        y, model.dconv_layers_6_scale[freq_idx][encdec_idx][layer_idx][1]);

    // if y_copy is shorter than y in the last dim
    // pad the last dim with zeros to match

    if (y_copy.dimension(2) < y.dimension(2))
    {
        // pad the last dim with zeros to match
        Eigen::Tensor3dXf padded_tensor_copy(
            y_copy.dimension(0), y_copy.dimension(1), y.dimension(2));
        padded_tensor_copy.setZero();
        padded_tensor_copy.slice(Eigen::array<Eigen::Index, 3>({0, 0, 0}),
                                 y_copy.dimensions()) = y_copy;
        y_copy = padded_tensor_copy;
    }

    // now sum with itself
    y = y + y_copy;
}

void demucscpp::common_encoder_layer(
    Eigen::Tensor3dXf &q,       // q = x = frequency
    const Eigen::Tensor3dXf &k, // k = xt = time
    const Eigen::Tensor1dXf &norm1_weight, const Eigen::Tensor1dXf &norm1_bias,
    const Eigen::Tensor1dXf &norm2_weight, const Eigen::Tensor1dXf &norm2_bias,
    const Eigen::MatrixXf &in_proj_weight, const Eigen::VectorXf &in_proj_bias,
    const Eigen::MatrixXf &out_proj_weight,
    const Eigen::VectorXf &out_proj_bias, const Eigen::VectorXf &gamma1_scale,
    const Eigen::Tensor1dXf &norm3_weight, const Eigen::Tensor1dXf &norm3_bias,
    const Eigen::MatrixXf &linear1_weight, const Eigen::VectorXf &linear1_bias,
    const Eigen::MatrixXf &linear2_weight, const Eigen::VectorXf &linear2_bias,
    const Eigen::VectorXf &gamma2_scale,
    const Eigen::Tensor1dXf &norm_out_weight,
    const Eigen::Tensor1dXf &norm_out_bias, const int num_heads,
    // optional params
    float eps, const bool self_attention)
{
    DEMUCS_PROFILE_SCOPE("common_encoder_layer");
    DEMUCS_PROFILE_LAPS(laps, "enc_layer");
    // Normalize x using the norm1 weights and biases
    Eigen::Tensor3dXf q_norm =
        demucscpp::layer_norm(q, norm1_weight, norm1_bias, eps);

    Eigen::Tensor3dXf k_norm;
    if (self_attention)
    {
        k_norm = q_norm;
    }
    else
    {
        k_norm = demucscpp::layer_norm(k, norm2_weight, norm2_bias, eps);
    }
    DEMUCS_PROFILE_LAP(laps, "norm1/2");

    // Cross-attention block
    // Compute Q, K, V matrices

    int B = q.dimension(0);
    int T = q.dimension(1);
    int C = q.dimension(2);

    int S = k.dimension(1);

    // Reshape q, k to 2D matrix of dimensions (T*B, C)

    // Use Eigen::Map to avoid manual loops for reshaping
    Eigen::MatrixXf q_norm_2d =
        Eigen::Map<const Eigen::MatrixXf>(q_norm.data(), T, C);
    Eigen::MatrixXf k_norm_2d =
        Eigen::Map<const Eigen::MatrixXf>(k_norm.data(), S, C);

    // Compute Q, K, V matrices
    Eigen::MatrixXf Q =
        q_norm_2d * in_proj_weight.block(0, 0, C, C).transpose();
    Eigen::MatrixXf K =
        k_norm_2d * in_proj_weight.block(C, 0, C, C).transpose();
    Eigen::MatrixXf V =
        k_norm_2d * in_proj_weight.block(2 * C, 0, C, C).transpose();

    Eigen::VectorXf q_bias = in_proj_bias.segment(0, C);
    Eigen::VectorXf k_bias = in_proj_bias.segment(C, C);
    Eigen::VectorXf v_bias = in_proj_bias.segment(2 * C, C);

    // copied from linear layer: ff1.rowwise() += linear1_bias.transpose();
    Q.rowwise() += q_bias.transpose();
    K.rowwise() += k_bias.transpose();
    V.rowwise() += v_bias.transpose();
    DEMUCS_PROFILE_LAP(laps, "qkv");

    int head_split = C / num_heads;

    // Attention, per head. (Rewritten for speed.) Head h is columns
    // [h * head_split, (h + 1) * head_split) of Q, K, V: no copies. The scores
    // are computed transposed, S x T, so that each query's softmax runs over a
    // contiguous column, with Eigen's vectorised exp.
    Eigen::MatrixXf cross_attn_out(T, C);
    Eigen::MatrixXf scores(S, T);
    const float scale = 1.0f / std::sqrt((float)head_split);
    for (int h = 0; h < num_heads; ++h)
    {
        const auto Q_head = Q.middleCols(h * head_split, head_split);
        const auto K_head = K.middleCols(h * head_split, head_split);
        const auto V_head = V.middleCols(h * head_split, head_split);

        scores.noalias() = (K_head * scale) * Q_head.transpose();
        for (int t = 0; t < T; ++t)
        {
            auto col = scores.col(t);
            const float max_val = col.maxCoeff();
            col = (col.array() - max_val).exp().matrix();
            col /= col.sum();
        }
        cross_attn_out.middleCols(h * head_split, head_split).noalias() =
            scores.transpose() * V_head;
    }
    DEMUCS_PROFILE_LAP(laps, "attention");

    // Copy q into q_2d (Map q to 2D matrix)
    Eigen::Map<Eigen::MatrixXf> q_2d(q.data(), T, C);

    // Apply output projection with gamma1_scale
    Eigen::MatrixXf out_proj = cross_attn_out * out_proj_weight.transpose();
    out_proj.array().rowwise() += out_proj_bias.transpose().array();
    out_proj = out_proj.array().rowwise() * gamma1_scale.transpose().array();

    // Add to q
    q_2d += out_proj;
    DEMUCS_PROFILE_LAP(laps, "out_proj");

    // before feedforward, apply norm3 to x i.e. q
    q_norm = demucscpp::layer_norm(q, norm3_weight, norm3_bias, eps);
    q_norm_2d = Eigen::Map<const Eigen::MatrixXf>(q_norm.data(), T, C);
    DEMUCS_PROFILE_LAP(laps, "norm3");

    // Feedforward block
    // Linear layer 1
    Eigen::MatrixXf ff1 = q_norm_2d * linear1_weight.transpose();
    ff1.rowwise() += linear1_bias.transpose();

    ff1 = demucscpp::gelu(ff1);
    DEMUCS_PROFILE_LAP(laps, "ff1+gelu");

    // Linear layer 2
    Eigen::MatrixXf ff2 = ff1 * linear2_weight.transpose();
    ff2.rowwise() += linear2_bias.transpose();

    // Apply gamma_2 scale directly on 2D matrix
    ff2 = ff2.array().rowwise() * gamma2_scale.transpose().array();

    // now x = x + self.gamma_2(self._ff_block(self.norm3(q))))
    q_2d += ff2;
    DEMUCS_PROFILE_LAP(laps, "ff2");

    // Map the 2D data back into a 3D tensor with dimensions (T, B, C)
    q = Eigen::TensorMap<Eigen::Tensor3dXf>(q_2d.data(), T, B, C);

    // Swap the first and last dimensions to get a tensor with dimensions (B, C,
    // T)
    Eigen::array<int, 3> permute_dims_3 = {1, 2, 0};
    Eigen::Tensor3dXf q_shuf = q.shuffle(permute_dims_3);

    // Normalize the output with norm_out/MyGroupNorm
    q = demucscpp::group_norm(q_shuf, norm_out_weight, norm_out_bias, 1, eps);

    Eigen::array<int, 3> permute_dims_4 = {0, 2, 1};
    q_shuf = q.shuffle(permute_dims_4);

    q = q_shuf;
    DEMUCS_PROFILE_LAP(laps, "shuffle+norm_out");
}

