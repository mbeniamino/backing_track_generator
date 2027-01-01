// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: v3 code removed; vectorised GELU.
// See ../README.md.

#ifndef LAYERS_HPP
#define LAYERS_HPP

#include "conv.hpp"
#include "model.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>
#include <unsupported/Eigen/SpecialFunctions>
#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

namespace demucscpp
{

void apply_dconv(const struct demucscpp::demucs_model &model,
                 Eigen::Tensor3dXf &y, int freq_idx, int encdec_idx,
                 int layer_idx, int mid_crop);

// used for implementing both self-attention and cross-attention
// let's not modify the second argument
void common_encoder_layer(
    Eigen::Tensor3dXf &q,       // q = x = frequency|time
    const Eigen::Tensor3dXf &k, // k = xt = time|frequency, _or_ k == q
    const Eigen::Tensor1dXf &norm1_weight, const Eigen::Tensor1dXf &norm1_bias,
    const Eigen::Tensor1dXf &norm2_weight, const Eigen::Tensor1dXf &norm2_bias,
    const Eigen::MatrixXf &in_proj_weight, const Eigen::VectorXf &in_proj_bias,
    const Eigen::MatrixXf &out_proj_weight,
    const Eigen::VectorXf &out_proj_bias, const Eigen::VectorXf &gamma_1_scale,
    const Eigen::Tensor1dXf &norm3_weight, const Eigen::Tensor1dXf &norm3_bias,
    const Eigen::MatrixXf &linear1_weight, const Eigen::VectorXf &linear1_bias,
    const Eigen::MatrixXf &linear2_weight, const Eigen::VectorXf &linear2_bias,
    const Eigen::VectorXf &gamma_2_scale,
    const Eigen::Tensor1dXf &norm_out_weight,
    const Eigen::Tensor1dXf &norm_out_bias, const int num_heads,
    float eps = 1e-5, const bool self_attention = false);

// y(i, j, k) = x with dimension d0 first, then d1, then d2 (as x.shuffle()).
Eigen::Tensor3dXf permute(const Eigen::Tensor3dXf &x, int d0, int d1, int d2);

// Elements [first, first + n) of dimension 1 or 2.
Eigen::Tensor3dXf crop(const Eigen::Tensor3dXf &x, int dim, long first, long n);

void add_to(Eigen::Tensor3dXf &y, const Eigen::Tensor3dXf &x);
Eigen::Tensor3dXf sum(const Eigen::Tensor3dXf &a, const Eigen::Tensor3dXf &b);

Eigen::Tensor3dXf group_norm_fused_gelu(const Eigen::Tensor3dXf &x,
                                        const Eigen::Tensor1dXf &w,
                                        const Eigen::Tensor1dXf &b, float eps);

Eigen::Tensor3dXf layer_norm(const Eigen::Tensor3dXf &x,
                             const Eigen::Tensor1dXf &weight,
                             const Eigen::Tensor1dXf &b, float eps);

Eigen::Tensor3dXf glu(const Eigen::Tensor3dXf &x, const int dim);

inline Eigen::MatrixXf gelu(const Eigen::MatrixXf &x)
{
    // exact (erf) GELU, with Eigen's vectorised erf
    return (0.5f * x.array() *
            (1.0f + (x.array() * 0.70710678118654752f).erf()))
        .matrix();
}

} // namespace demucscpp


#endif // LAYERS_HPP
