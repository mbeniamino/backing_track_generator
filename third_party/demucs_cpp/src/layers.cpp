// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: v3 code
// removed; errors are exceptions instead of exit(); faster norms, GLU and
// attention. See ../README.md.

#include "layers.hpp"
#include <algorithm>
#include <stdexcept>
#include <array>
#include <vector>
#include <cmath>
#include "profile.hpp"
#include "conv.hpp"
#include "model.hpp"
#include "team.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

using demucscpp::parallel_chunks;
using demucscpp::parallel_for;
using Array = Eigen::Map<Eigen::ArrayXf>;
using ConstArray = Eigen::Map<const Eigen::ArrayXf>;

// How many steps of the last dimension to give to a thread at a time, for
// elementwise work on tensors with `inner` elements per step. (A multiple of
// 16, so that vectorised loops have the same remainders as over the whole.)
static long steps(long inner)
{
    return std::max(16L, (32768 / std::max(1L, inner) + 15) / 16 * 16);
}

Eigen::Tensor3dXf demucscpp::permute(const Eigen::Tensor3dXf &x, int d0, int d1,
                                     int d2)
{
    DEMUCS_PROFILE_SCOPE("permute");
    const std::array<long, 3> stride = {1, long(x.dimension(0)),
                                        long(x.dimension(0)) * x.dimension(1)};
    const long n0 = x.dimension(d0), n1 = x.dimension(d1), n2 = x.dimension(d2);
    const long s0 = stride[d0], s1 = stride[d1], s2 = stride[d2];
    Eigen::Tensor3dXf y(n0, n1, n2);
    // Small tiles: with strides that are multiples of large powers of two only
    // a few rows fit in the cache at a time.
    constexpr long TILE = 8;
    parallel_chunks(n1, std::max(TILE, 65536 / (n0 * n2) / TILE * TILE),
                    [&](long j0, long j1)
                    {
                        for (long k = 0; k < n2; ++k)
                            for (long jt = j0; jt < j1; jt += TILE)
                                for (long it = 0; it < n0; it += TILE)
                                    for (long j = jt; j < std::min(jt + TILE, j1); ++j)
                                    {
                                        float *out = y.data() + n0 * (j + n1 * k);
                                        const float *in = x.data() + s1 * j + s2 * k;
                                        for (long i = it; i < std::min(it + TILE, n0); ++i)
                                            out[i] = in[s0 * i];
                                    }
                    });
    return y;
}

void demucscpp::add_to(Eigen::Tensor3dXf &y, const Eigen::Tensor3dXf &x)
{
    DEMUCS_PROFILE_SCOPE("add_to");
    eigen_assert(y.size() == x.size());
    parallel_chunks(y.size(), 65536, [&](long from, long to)
                    { Array(y.data() + from, to - from) +=
                      ConstArray(x.data() + from, to - from); });
}

Eigen::Tensor3dXf demucscpp::sum(const Eigen::Tensor3dXf &a,
                                 const Eigen::Tensor3dXf &b)
{
    DEMUCS_PROFILE_SCOPE("sum");
    eigen_assert(a.size() == b.size());
    Eigen::Tensor3dXf y(a.dimensions());
    parallel_chunks(y.size(), 65536, [&](long from, long to)
                    { Array(y.data() + from, to - from) =
                          ConstArray(a.data() + from, to - from) +
                          ConstArray(b.data() + from, to - from); });
    return y;
}

Eigen::Tensor3dXf demucscpp::crop(const Eigen::Tensor3dXf &x, int dim,
                                  long first, long n)
{
    DEMUCS_PROFILE_SCOPE("crop");
    eigen_assert(dim == 1 || dim == 2);
    Eigen::array<Eigen::Index, 3> dims = x.dimensions();
    dims[dim] = n;
    Eigen::Tensor3dXf y(dims);
    const long A = x.dimension(0), B = x.dimension(1);
    const float *in = x.data() + first * (dim == 1 ? A : A * B);
    parallel_chunks(dims[2], steps(A * dims[1]), [&](long from, long to)
    {
        for (long k = from; k < to; ++k)
            std::copy_n(in + A * B * k, A * dims[1], y.data() + A * dims[1] * k);
    });
    return y;
}

// Normalisation (rewritten for speed: one sweep over the data in memory order
// per pass, double accumulators, no temporary slices). Variances are biased
// (divided by n), as in PyTorch's GroupNorm/LayerNorm.

// Group norm with one group of x: (A, C, W), column-major (A varies fastest):
// every a is normalised over all of C and W.
namespace
{
struct group_stats
{
    Eigen::ArrayXf mean, inv_std; // one per a
};
} // namespace

static group_stats statistics(const Eigen::Tensor3dXf &x, float eps)
{
    const long A = x.dimension(0), C = x.dimension(1), W = x.dimension(2);
    const long chunk = steps(A * C), chunks = (W + chunk - 1) / chunk;
    // double accumulators keep E[x^2] - E[x]^2 accurate at these sizes
    Eigen::ArrayXXd sum = Eigen::ArrayXXd::Zero(A, chunks);
    Eigen::ArrayXXd sum2 = Eigen::ArrayXXd::Zero(A, chunks);
    parallel_for(int(chunks), [&](int k)
    {
        const long from = k * chunk, to = std::min(W, from + chunk);
        if (A == 1)
        {
            const auto v = ConstArray(x.data() + C * from, C * (to - from)).cast<double>();
            sum(0, k) = v.sum();
            sum2(0, k) = v.square().sum();
            return;
        }
        Eigen::ArrayXd s1 = Eigen::ArrayXd::Zero(A), s2 = s1;
        for (long i = C * from; i < C * to; ++i)
        {
            const float *row = x.data() + A * i;
            for (long a = 0; a < A; ++a)
            {
                const double v = row[a];
                s1[a] += v;
                s2[a] += v * v;
            }
        }
        sum.col(k) = s1;
        sum2.col(k) = s2;
    });
    const double n = double(C) * W;
    const Eigen::ArrayXd mean = sum.rowwise().sum() / n;
    const Eigen::ArrayXd variance =
        (sum2.rowwise().sum() / n - mean * mean).max(0.0);
    return {mean.cast<float>(), (variance + double(eps)).sqrt().inverse().cast<float>()};
}

Eigen::Tensor3dXf
demucscpp::group_norm_fused_gelu(const Eigen::Tensor3dXf &x,
                                 const Eigen::Tensor1dXf &weight,
                                 const Eigen::Tensor1dXf &bias, float eps)
{
    DEMUCS_PROFILE_SCOPE("group_norm_fused_gelu");
    const long A = x.dimension(0), C = x.dimension(1), W = x.dimension(2);
    const group_stats st = statistics(x, eps);
    Eigen::Tensor3dXf y(x.dimensions());
    const auto gelu = [](auto &&v)
    { v = 0.5f * v * (1.0f + (v * 0.70710678118654752f).erf()); };
    parallel_chunks(W, steps(A * C), [&](long from, long to)
    {
        for (long w = from; w < to; ++w)
        {
            const float *in = x.data() + A * C * w;
            float *out = y.data() + A * C * w;
            if (A == 1)
            {
                Array o(out, C);
                o = (ConstArray(in, C) - st.mean[0]) * st.inv_std[0] *
                        ConstArray(weight.data(), C) +
                    ConstArray(bias.data(), C);
                gelu(o);
                continue;
            }
            for (long c = 0; c < C; ++c)
            {
                Array o(out + A * c, A);
                o = (ConstArray(in + A * c, A) - st.mean) * st.inv_std * weight(c) + bias(c);
                gelu(o);
            }
        }
    });
    return y;
}

// The end of a DConv block: group norm of x: (A, 2 C, W), GLU, scale, and sum
// with the block's input (A, C, <= W; zeros past its end).
static Eigen::Tensor3dXf
norm_glu_scale_sum(const Eigen::Tensor3dXf &x, const Eigen::Tensor1dXf &weight,
                   const Eigen::Tensor1dXf &bias, const Eigen::Tensor1dXf &scale,
                   const Eigen::Tensor3dXf &residual, float eps)
{
    DEMUCS_PROFILE_SCOPE("norm_glu_scale_sum");
    const long A = x.dimension(0), C = x.dimension(1) / 2, W = x.dimension(2);
    const group_stats st = statistics(x, eps);
    Eigen::Tensor3dXf y(A, C, W);
    demucscpp::parallel_chunks(W, steps(2 * A * C), [&](long from, long to)
    {
        for (long w = from; w < to; ++w)
        {
            const float *in = x.data() + 2 * A * C * w;
            float *out = y.data() + A * C * w;
            const bool add = w < residual.dimension(2);
            const float *res = add ? residual.data() + A * C * w : nullptr;
            if (A == 1)
            {
                const auto norm = [&](long c0)
                {
                    return (ConstArray(in + c0, C) - st.mean[0]) * st.inv_std[0] *
                               ConstArray(weight.data() + c0, C) +
                           ConstArray(bias.data() + c0, C);
                };
                Array o(out, C);
                o = norm(0) / (1.0f + (-norm(C)).exp()) * ConstArray(scale.data(), C);
                if (add)
                    o += ConstArray(res, C);
                continue;
            }
            for (long c = 0; c < C; ++c)
            {
                const auto norm = [&](long k)
                {
                    return (ConstArray(in + A * k, A) - st.mean) * st.inv_std *
                               weight(k) +
                           bias(k);
                };
                Array o(out + A * c, A);
                o = norm(c) / (1.0f + (-norm(C + c)).exp()) * scale(c);
                if (add)
                    o += ConstArray(res + A * c, A);
            }
        }
    });
    return y;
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
    parallel_chunks(outer, steps(2 * half), [&](long from, long to)
    {
        for (long o = from; o < to; ++o)
        {
            ConstArray first(x.data() + 2 * half * o, half);
            ConstArray second(x.data() + 2 * half * o + half, half);
            Array(y.data() + half * o, half) = first / (1.0f + (-second).exp());
        }
    });
    return y;
}

// Rows [from, from + n) of x: (T, C), each normalised over C, to out: (n, C).
static void layer_norm_rows(const float *x, long T, long C, long from, long n,
                            const float *weight, const float *bias, float eps,
                            float *out)
{
    Eigen::ArrayXd mean = Eigen::ArrayXd::Zero(n), m2 = mean;
    for (long c = 0; c < C; ++c)
        mean += ConstArray(x + T * c + from, n).cast<double>();
    mean /= double(C);
    for (long c = 0; c < C; ++c)
        m2 += (ConstArray(x + T * c + from, n).cast<double>() - mean).square();
    const Eigen::ArrayXf mu = mean.cast<float>();
    const Eigen::ArrayXf inv =
        (m2 / double(C) + double(eps)).sqrt().inverse().cast<float>();
    for (long c = 0; c < C; ++c)
        Array(out + n * c, n) =
            (ConstArray(x + T * c + from, n) - mu) * inv * weight[c] + bias[c];
}

// Rows of the transformer's matrices (tokens x channels) per piece of work.
constexpr long ROWS = 96;

Eigen::Tensor3dXf demucscpp::layer_norm(const Eigen::Tensor3dXf &x,
                                        const Eigen::Tensor1dXf &weight,
                                        const Eigen::Tensor1dXf &bias,
                                        float eps)
{
    DEMUCS_PROFILE_SCOPE("layer_norm");
    // x: (1, T, C); normalises each t over C, affine transform indexed by c.
    const long T = x.dimension(1), C = x.dimension(2);
    Eigen::Tensor3dXf y(x.dimensions());
    parallel_chunks(T, ROWS, [&](long from, long to)
    {
        Eigen::MatrixXf rows(to - from, C);
        layer_norm_rows(x.data(), T, C, from, to - from, weight.data(),
                        bias.data(), eps, rows.data());
        Eigen::Map<Eigen::MatrixXf>(y.data(), T, C).middleRows(from, to - from) = rows;
    });
    return y;
}

void demucscpp::apply_dconv(const struct demucscpp::demucs_model &model,
                            Eigen::Tensor3dXf &y, int freq_idx, int encdec_idx,
                            int layer_idx, int mid_crop)
{
    DEMUCS_PROFILE_SCOPE("apply_dconv");
    // Two blocks that differ in the dilation of the first convolution.
    // (The numbers of channels come from the weights.)
    for (int block = 0; block < 2; ++block)
    {
        const auto &w0 =
            model.dconv_layers_0_conv1d_weight[freq_idx][encdec_idx][layer_idx][block];
        const auto &b0 =
            model.dconv_layers_0_conv1d_bias[freq_idx][encdec_idx][layer_idx][block];
        Eigen::Tensor3dXf h =
            block == 0 ? detail::conv1d_impl<3, 1, 1, 1>(y, w0, b0, false)
                       : detail::conv1d_impl<3, 1, 2, 2>(y, w0, b0, false);
        if (block == 1 && h.dimension(2) != mid_crop)
        {
            h = demucscpp::crop(h, 2, 0, mid_crop);
        }
        h = demucscpp::group_norm_fused_gelu(
            h,
            model.dconv_layers_1_groupnorm_weight[freq_idx][encdec_idx][layer_idx][block],
            model.dconv_layers_1_groupnorm_bias[freq_idx][encdec_idx][layer_idx][block],
            1e-05);
        h = detail::conv1d_impl<1, 1, 0, 1>(
            h,
            model.dconv_layers_3_conv1d_weight[freq_idx][encdec_idx][layer_idx][block],
            model.dconv_layers_3_conv1d_bias[freq_idx][encdec_idx][layer_idx][block],
            false);
        y = norm_glu_scale_sum(
            h,
            model.dconv_layers_4_groupnorm_weight[freq_idx][encdec_idx][layer_idx][block],
            model.dconv_layers_4_groupnorm_bias[freq_idx][encdec_idx][layer_idx][block],
            model.dconv_layers_6_scale[freq_idx][encdec_idx][layer_idx][block], y,
            1e-05);
    }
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
    // (Rewritten for speed: the tokens are processed in groups of ROWS, each
    // going through as many steps as possible while in the cache.)
    using Matrix = Eigen::MatrixXf;
    using MatrixMap = Eigen::Map<Matrix>;
    const long T = q.dimension(1), S = k.dimension(1), C = q.dimension(2);
    const auto W_in = in_proj_weight.transpose(); // (C, 3 C): Q, K, V
    MatrixMap x(q.data(), T, C);

    // Queries, keys and values
    Matrix Q(T, C), K(S, C), V(S, C);
    const long q_pieces = (T + ROWS - 1) / ROWS, k_pieces = (S + ROWS - 1) / ROWS;
    const auto project = [&](const Matrix &rows, Matrix &to, long from, int which)
    {
        auto out = to.middleRows(from, rows.rows());
        out.noalias() = rows * W_in.middleCols(which * C, C);
        out.rowwise() += in_proj_bias.segment(which * C, C).transpose();
    };
    parallel_for(int(self_attention ? q_pieces : q_pieces + k_pieces), [&](int i)
    {
        const bool of_q = i < q_pieces;
        const long from = ROWS * (of_q ? i : i - q_pieces);
        const long n = std::min(ROWS, (of_q ? T : S) - from);
        Matrix rows(n, C);
        if (of_q)
            layer_norm_rows(q.data(), T, C, from, n, norm1_weight.data(),
                            norm1_bias.data(), eps, rows.data());
        else
            layer_norm_rows(k.data(), S, C, from, n, norm2_weight.data(),
                            norm2_bias.data(), eps, rows.data());
        if (of_q)
            project(rows, Q, from, 0);
        if (!of_q || self_attention)
        {
            project(rows, K, from, 1);
            project(rows, V, from, 2);
        }
    });
    DEMUCS_PROFILE_LAP(laps, "norm1/2, qkv");

    // Attention, per head and group of queries. Head h is columns
    // [h * head_split, (h + 1) * head_split) of Q, K, V: no copies. The scores
    // are computed transposed, S x queries, so that each query's softmax runs
    // over a contiguous column, with Eigen's vectorised exp.
    const long head_split = C / num_heads;
    const float scale = 1.0f / std::sqrt((float)head_split);
    Matrix attention(T, C);
    parallel_for(int(q_pieces * num_heads), [&](int i)
    {
        const long from = i % q_pieces * ROWS, n = std::min(ROWS, T - from);
        const long col = i / q_pieces * head_split;
        Matrix scores(S, n);
        scores.noalias() = K.middleCols(col, head_split) *
                           (Q.block(from, col, n, head_split) * scale).transpose();
        for (long t = 0; t < n; ++t)
        {
            auto s = scores.col(t);
            const float max_val = s.maxCoeff();
            s = (s.array() - max_val).exp().matrix();
            s /= s.sum();
        }
        attention.block(from, col, n, head_split).noalias() =
            scores.transpose() * V.middleCols(col, head_split);
    });
    DEMUCS_PROFILE_LAP(laps, "attention");

    // Output projection and feedforward block:
    //   x = x + gamma_1(out_proj(attention))
    //   x = x + gamma_2(linear2(gelu(linear1(norm3(x)))))
    parallel_chunks(T, ROWS, [&](long from, long to)
    {
        const long n = to - from;
        auto rows = x.middleRows(from, n);
        Matrix out(n, C);
        out.noalias() = attention.middleRows(from, n) * out_proj_weight.transpose();
        out.rowwise() += out_proj_bias.transpose();
        out = out.array().rowwise() * gamma1_scale.transpose().array();
        rows += out;

        layer_norm_rows(q.data(), T, C, from, n, norm3_weight.data(),
                        norm3_bias.data(), eps, out.data());
        Matrix ff(n, linear1_weight.rows());
        ff.noalias() = out * linear1_weight.transpose();
        ff.rowwise() += linear1_bias.transpose();
        ff = demucscpp::gelu(ff);
        out.noalias() = ff * linear2_weight.transpose();
        out.rowwise() += linear2_bias.transpose();
        out = out.array().rowwise() * gamma2_scale.transpose().array();
        rows += out;
    });
    DEMUCS_PROFILE_LAP(laps, "out_proj, feedforward");

    // norm_out (MyGroupNorm): one group, normalised over all tokens and
    // channels, affine transform indexed by channel
    const group_stats st = statistics(q, eps);
    parallel_for(int(C), [&](int c)
    {
        auto col = x.col(c).array();
        col = (col - st.mean[0]) * st.inv_std[0] * norm_out_weight(c) +
              norm_out_bias(c);
    });
    DEMUCS_PROFILE_LAP(laps, "norm_out");
}
