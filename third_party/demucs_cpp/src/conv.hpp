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
// See conv.cpp.
void bias_gelu(float *y, int channels, long positions, const float *bias,
               bool gelu);
void conv2d_gemm(const float *x, int Ci, int H, int W, const Eigen::MatrixXf &Wm,
                 const float *bias, int Co, int Kh, int Kw, int sh, int sw,
                 int ph, int pw, int dh, int dw, float *y, int Ho, int Wo,
                 bool gelu);
void conv2d_tr_gemm(const float *x, int Ci, int H, int W,
                    const Eigen::MatrixXf &WmT, const float *bias, int Co,
                    int Kh, int Kw, int sh, int sw, int ph, int pw, int dh,
                    int dw, float *y, int Ho, int Wo, bool gelu);
void conv1d_batched(const float *x, int A, int Ci, int L,
                    const Eigen::MatrixXf &Wstack, const float *bias, int Co,
                    int K, int s, int p, int d, float *y, int Lo, bool gelu);

// Output length as upstream computes it: ceil((in + 2p - (k - 1) - 1) / s) + 1,
// without the dilation (for the dilated convolutions this gives two extra
// positions, which the callers crop) and rounding up (which reproduces
// Demucs' padding of the time branch to a multiple of the stride).
inline int conv_out_len(int in, int k, int s, int p)
{
    return static_cast<int>(std::ceil((float)(in + 2 * p - (k - 1) - 1) / s)) +
           1;
}

// w: (Co, Ci, Kh, Kw) -> Wm (Co x Ci*Kh*Kw), column (kh * Kw + kw) * Ci + ci
inline Eigen::MatrixXf conv_weights(const Eigen::Tensor4dXf &w)
{
    const int Co = w.dimension(0), Ci = w.dimension(1), Kh = w.dimension(2),
              Kw = w.dimension(3);
    Eigen::MatrixXf Wm(Co, Ci * Kh * Kw);
    for (int kw = 0; kw < Kw; ++kw)
        for (int kh = 0; kh < Kh; ++kh)
            for (int ci = 0; ci < Ci; ++ci)
                for (int co = 0; co < Co; ++co)
                    Wm(co, (kh * Kw + kw) * Ci + ci) = w(co, ci, kh, kw);
    return Wm;
}

// w: (Ci, Co, Kh, Kw) -> WmT (Co*Kh*Kw x Ci), row (kh * Kw + kw) * Co + co
inline Eigen::MatrixXf conv_tr_weights(const Eigen::Tensor4dXf &w)
{
    const int Ci = w.dimension(0), Co = w.dimension(1), Kh = w.dimension(2),
              Kw = w.dimension(3);
    Eigen::MatrixXf WmT(Co * Kh * Kw, Ci);
    for (int kw = 0; kw < Kw; ++kw)
        for (int kh = 0; kh < Kh; ++kh)
            for (int co = 0; co < Co; ++co)
                for (int ci = 0; ci < Ci; ++ci)
                    WmT((kh * Kw + kw) * Co + co, ci) = w(ci, co, kh, kw);
    return WmT;
}

inline Eigen::Tensor4dXf as_4d(const Eigen::Tensor3dXf &w)
{
    return w.reshape(Eigen::array<int, 4>{
        {(int)w.dimension(0), (int)w.dimension(1), (int)w.dimension(2), 1}});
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
    conv2d_gemm(x.data(), Ci, H, W, conv_weights(w), b.data(), Co,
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
        conv2d_gemm(x.data(), Ci, L, 1, conv_weights(as_4d(w)), b.data(), Co,
                    kernel_size, 1, stride, 1, pad, 0, dilation, 1, y.data(),
                    Lo, 1, gelu);
    }
    else
    {
        // Wstack (Ci*K x Co), row ci + Ci * k
        Eigen::MatrixXf Wstack(Ci * kernel_size, Co);
        for (int k = 0; k < kernel_size; ++k)
            for (int ci = 0; ci < Ci; ++ci)
                for (int co = 0; co < Co; ++co)
                    Wstack(ci + Ci * k, co) = w(co, ci, k);
        conv1d_batched(x.data(), A, Ci, L, Wstack, b.data(), Co, kernel_size,
                       stride, pad, dilation, y.data(), Lo, gelu);
    }
    return y;
}

// x: (C, H, W)
template <int kernel_height, int kernel_width, int stride_height,
          int stride_width, int pad_height, int pad_width, int dilation_height,
          int dilation_width>
Eigen::Tensor3dXf conv2d_tr_impl(const Eigen::Tensor3dXf &x,
                                 const Eigen::Tensor4dXf &w,
                                 const Eigen::Tensor1dXf &b, bool gelu)
{
    const int Ci = x.dimension(0), H = x.dimension(1), W = x.dimension(2);
    const int Co = w.dimension(1);
    const int Ho = (H - 1) * stride_height +
                   (kernel_height - 1) * dilation_height + 1 - 2 * pad_height;
    const int Wo = (W - 1) * stride_width + (kernel_width - 1) * dilation_width +
                   1 - 2 * pad_width;
    Eigen::Tensor3dXf y(Co, Ho, Wo);
    conv2d_tr_gemm(x.data(), Ci, H, W, conv_tr_weights(w), b.data(), Co,
                   kernel_height, kernel_width, stride_height, stride_width,
                   pad_height, pad_width, dilation_height, dilation_width,
                   y.data(), Ho, Wo, gelu);
    return y;
}

// x: (A, C, L), transposed convolution along L
template <int kernel_size, int stride, int pad, int dilation>
Eigen::Tensor3dXf conv1d_tr_impl(const Eigen::Tensor3dXf &x,
                                 const Eigen::Tensor3dXf &w,
                                 const Eigen::Tensor1dXf &b, bool gelu)
{
    if (x.dimension(0) == 1)
    {
        // (1, C, L) has the memory layout of (C, L, 1)
        Eigen::TensorMap<const Eigen::Tensor3dXf> x2(
            x.data(), x.dimension(1), x.dimension(2), 1);
        Eigen::Tensor3dXf y =
            conv2d_tr_impl<kernel_size, 1, stride, 1, pad, 0, dilation, 1>(
                x2, as_4d(w), b, gelu);
        return y.reshape(Eigen::array<int, 3>{
            {1, (int)y.dimension(0), (int)y.dimension(1)}});
    }
    Eigen::Tensor3dXf x_shuff = x.shuffle(Eigen::array<int, 3>({1, 2, 0}));
    Eigen::Tensor3dXf y =
        conv2d_tr_impl<kernel_size, 1, stride, 1, pad, 0, dilation, 1>(
            x_shuff, as_4d(w), b, gelu);
    return y.shuffle(Eigen::array<int, 3>({2, 0, 1}));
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
