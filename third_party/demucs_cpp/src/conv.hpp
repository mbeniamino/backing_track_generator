// Derived from demucs.cpp (https://github.com/sevagh/demucs.cpp, MIT License,
// Copyright (c) 2023 Sevag H), modified for Backing Track Generator: the
// convolutions are computed by the kernels in conv.cpp (blocked im2col, direct
// transposed convolution, no layout shuffles) instead of a whole-tensor
// im2col. Same signatures and results. See ../README.md.

#ifndef CONV_HPP
#define CONV_HPP

#include "model.hpp"
#include "tensor.hpp"
#include "profile.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <unsupported/Eigen/CXX11/Tensor>

namespace demucscpp
{

namespace detail
{
// See conv.cpp. The weights are used as stored: w is (Co, Ci, Kh, Kw) for
// conv2d, (Co, Ci, K) for conv1d and (Ci, Co, Kh) for the transposed one.
void conv2d_gemm(const float *x, int Ci, int H, int W, const float *w,
                 const float *bias, int Co, int Kh, int Kw, int sh, int sw,
                 int ph, int pw, int dh, int dw, float *y, int Ho, int Wo,
                 bool gelu);
void conv2d_tr_gemm(const float *x, int Ci, int H, int W, const float *w,
                    const float *bias, int Co, int Kh, int sh, float *y, int Ho,
                    bool gelu);
void conv1d_batched(const float *x, int A, int Ci, int L, const float *w,
                    const float *bias, int Co, int K, int s, int p, int d,
                    float *y, int Lo, bool gelu);

// Output length as upstream computes it: ceil((in + 2p - (k - 1) - 1) / s) + 1,
// without the dilation (for the dilated convolutions this gives two extra
// positions, which the callers crop) and rounding up (which reproduces
// Demucs' padding of the time branch to a multiple of the stride).
inline int conv_out_len(int in, int k, int s, int p)
{
    return static_cast<int>(std::ceil((float)(in + 2 * p - (k - 1) - 1) / s)) +
           1;
}

// x: (C, H, W)
template <int kernel_height, int kernel_width, int stride_height,
          int stride_width, int pad_height, int pad_width, int dilation_height,
          int dilation_width>
Eigen::Tensor3dXf conv2d_impl(const Eigen::Tensor3dXf &x,
                              const Eigen::Tensor4dXf &w,
                              const Eigen::Tensor1dXf &b, bool gelu)
{
    const int Ci = x.dimension(0), H = x.dimension(1), W = x.dimension(2);
    const int Co = w.dimension(0);
    const int Ho = conv_out_len(H, kernel_height, stride_height, pad_height);
    const int Wo = conv_out_len(W, kernel_width, stride_width, pad_width);
    Eigen::Tensor3dXf y(Co, Ho, Wo);
    conv2d_gemm(x.data(), Ci, H, W, w.data(), b.data(), Co,
                kernel_height, kernel_width, stride_height, stride_width,
                pad_height, pad_width, dilation_height, dilation_width,
                y.data(), Ho, Wo, gelu);
    return y;
}

// x: (A, C, L), convolved along L
template <int kernel_size, int stride, int pad, int dilation>
Eigen::Tensor3dXf conv1d_impl(const Eigen::Tensor3dXf &x,
                              const Eigen::Tensor3dXf &w,
                              const Eigen::Tensor1dXf &b, bool gelu)
{
    const int A = x.dimension(0), Ci = x.dimension(1), L = x.dimension(2);
    const int Co = w.dimension(0);
    const int Lo = conv_out_len(L, kernel_size, stride, pad);
    Eigen::Tensor3dXf y(A, Co, Lo);
    if (A == 1)
    {
        // (1, C, L) has the memory layout of (C, L, 1)
        conv2d_gemm(x.data(), Ci, L, 1, w.data(), b.data(), Co,
                    kernel_size, 1, stride, 1, pad, 0, dilation, 1, y.data(),
                    Lo, 1, gelu);
    }
    else
    {
        conv1d_batched(x.data(), A, Ci, L, w.data(), b.data(), Co, kernel_size,
                       stride, pad, dilation, y.data(), Lo, gelu);
    }
    return y;
}

// x: (C, H, W), transposed convolution along H, without padding or dilation
inline Eigen::Tensor3dXf conv_tr_impl(const float *x, int Ci, int H, int W,
                                      const float *w, int Co, int kernel,
                                      int stride, const Eigen::Tensor1dXf &b,
                                      bool gelu)
{
    const int Ho = (H - 1) * stride + kernel;
    Eigen::Tensor3dXf y(Co, Ho, W);
    conv2d_tr_gemm(x, Ci, H, W, w, b.data(), Co, kernel, stride, y.data(), Ho,
                   gelu);
    return y;
}

template <int kernel_height, int kernel_width, int stride_height,
          int stride_width, int pad_height, int pad_width, int dilation_height,
          int dilation_width>
Eigen::Tensor3dXf conv2d_tr_impl(const Eigen::Tensor3dXf &x,
                                 const Eigen::Tensor4dXf &w,
                                 const Eigen::Tensor1dXf &b, bool gelu)
{
    static_assert(kernel_width == 1 && stride_width == 1 && pad_height == 0 &&
                  pad_width == 0 && dilation_height == 1 && dilation_width == 1);
    return conv_tr_impl(x.data(), x.dimension(0), x.dimension(1),
                        x.dimension(2), w.data(), w.dimension(1), kernel_height,
                        stride_height, b, gelu);
}

// x: (1, C, L), transposed convolution along L
template <int kernel_size, int stride, int pad, int dilation>
Eigen::Tensor3dXf conv1d_tr_impl(const Eigen::Tensor3dXf &x,
                                 const Eigen::Tensor3dXf &w,
                                 const Eigen::Tensor1dXf &b, bool gelu)
{
    static_assert(pad == 0 && dilation == 1);
    eigen_assert(x.dimension(0) == 1);
    // (1, C, L) has the memory layout of (C, L, 1)
    Eigen::Tensor3dXf y =
        conv_tr_impl(x.data(), x.dimension(1), x.dimension(2), 1, w.data(),
                     w.dimension(1), kernel_size, stride, b, gelu);
    y.resize(1, y.dimension(0), y.dimension(1)); // same size: keeps the data
    return y;
}
} // namespace detail

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d(const Eigen::Tensor3dXf &x, const Eigen::Tensor4dXf &w,
                         const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv2d") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_height) + "," + std::to_string(kernel_width) + "," + std::to_string(stride_height) + "," + std::to_string(stride_width) + "," + std::to_string(pad_height) + "," + std::to_string(pad_width) + "," + std::to_string(dilation_height) + "," + std::to_string(dilation_width) + ">");
    return detail::conv2d_impl<kernel_height, kernel_width, stride_height,
                               stride_width, pad_height, pad_width,
                               dilation_height, dilation_width>(x, w, b, false);
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d_fused_gelu(const Eigen::Tensor3dXf &x,
                                    const Eigen::Tensor4dXf &w,
                                    const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv2d_fused_gelu") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_height) + "," + std::to_string(kernel_width) + ">");
    return detail::conv2d_impl<kernel_height, kernel_width, stride_height,
                               stride_width, pad_height, pad_width,
                               dilation_height, dilation_width>(x, w, b, true);
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d(const Eigen::Tensor3dXf &x, const Eigen::Tensor3dXf &w,
                         const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv1d") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_size) + "," + std::to_string(stride) + "," + std::to_string(pad) + "," + std::to_string(dilation) + ">");
    return detail::conv1d_impl<kernel_size, stride, pad, dilation>(x, w, b,
                                                                    false);
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d_fused_gelu(const Eigen::Tensor3dXf &x,
                                    const Eigen::Tensor3dXf &w,
                                    const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv1d_fused_gelu") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_size) + "," + std::to_string(stride) + "," + std::to_string(pad) + "," + std::to_string(dilation) + ">");
    return detail::conv1d_impl<kernel_size, stride, pad, dilation>(x, w, b,
                                                                    true);
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d_tr(const Eigen::Tensor3dXf &x,
                            const Eigen::Tensor4dXf &w,
                            const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv2d_tr") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_height) + "," + std::to_string(kernel_width) + ">");
    return detail::conv2d_tr_impl<kernel_height, kernel_width, stride_height,
                                  stride_width, pad_height, pad_width,
                                  dilation_height, dilation_width>(x, w, b,
                                                                   false);
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d_tr_fused_gelu(const Eigen::Tensor3dXf &x,
                                       const Eigen::Tensor4dXf &w,
                                       const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv2d_tr_fused_gelu") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_height) + "," + std::to_string(kernel_width) + ">");
    return detail::conv2d_tr_impl<kernel_height, kernel_width, stride_height,
                                  stride_width, pad_height, pad_width,
                                  dilation_height, dilation_width>(x, w, b,
                                                                   true);
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d_tr(const Eigen::Tensor3dXf &x,
                            const Eigen::Tensor3dXf &w,
                            const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv1d_tr") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_size) + "," + std::to_string(stride) + ">");
    return detail::conv1d_tr_impl<kernel_size, stride, pad, dilation>(x, w, b,
                                                                       false);
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d_tr_fused_gelu(const Eigen::Tensor3dXf &x,
                                       const Eigen::Tensor3dXf &w,
                                       const Eigen::Tensor1dXf &b)
{
    DEMUCS_PROFILE_SCOPE(std::string("conv1d_tr_fused_gelu") + "<" + std::to_string(in_channels) + "," + std::to_string(out_channels) + "," + std::to_string(kernel_size) + "," + std::to_string(stride) + ">");
    return detail::conv1d_tr_impl<kernel_size, stride, pad, dilation>(x, w, b,
                                                                       true);
}

} // namespace demucscpp

#endif // CONV_HPP
