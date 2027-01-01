// Part of the modified demucs.cpp copy in Backing Track Generator (not upstream):
// the convolution kernels behind the templates in conv.hpp, rewritten for
// speed. Same results as upstream's im2col + GEMM, without materialising the
// whole im2col matrix (or the mostly-zero one of the transposed convolution)
// and without shuffling tensors to and from another layout.
//
// The loops are split between the threads of the team, if there is one
// (team.hpp).
//
// Layouts (Eigen tensors are column-major, the first index varies fastest):
// - conv2d / conv2d_tr: x is (C, H, W): each position's channels are contiguous.
// - conv1d / conv1d_tr: x is (A, C, L), convolved along L for every a.

#include "conv.hpp"

#include "team.hpp"
#include <algorithm>
#include <cstring>
#include <vector>
#include <unsupported/Eigen/SpecialFunctions>

namespace demucscpp::detail
{

namespace
{

// Output positions per block of conv2d_gemm: the block's patch matrix
// (Ci*Kh*Kw x block) stays a few MB.
constexpr int POSITIONS_PER_BLOCK = 1024;

using MatrixMap = Eigen::Map<Eigen::MatrixXf>;
using ConstMatrixMap = Eigen::Map<const Eigen::MatrixXf>;

template <typename Derived> void gelu_inplace(Eigen::ArrayBase<Derived> &&a)
{
    a = 0.5f * a * (1.0f + (a * 0.70710678118654752f).erf());
}

} // namespace

static void bias_gelu(float *y, int channels, long positions,
                      const float *bias, bool gelu)
{
    MatrixMap Y(y, channels, positions);
    Y.colwise() += Eigen::Map<const Eigen::VectorXf>(bias, channels);
    if (gelu)
    {
        gelu_inplace(Y.array());
    }
}

void conv2d_gemm(const float *x, int Ci, int H, int W, const float *w,
                 const float *bias, int Co, int Kh, int Kw, int sh, int sw,
                 int ph, int pw, int dh, int dw, float *y, int Ho, int Wo,
                 bool gelu)
{
    const int R = Ci * Kh * Kw;
    const ConstMatrixMap Wm(w, Co, R);
    parallel_chunks(
        long(Ho) * Wo, POSITIONS_PER_BLOCK,
        [&](long p0, long p1)
        {
            const int nb = int(p1 - p0);
            MatrixMap Y(y + Co * p0, Co, nb);
            if (Kh == 1 && Kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0)
            {
                // the patches are the input itself
                Y.noalias() = Wm * ConstMatrixMap(x + Ci * p0, Ci, nb);
                bias_gelu(Y.data(), Co, nb, bias, gelu);
                return;
            }
            thread_local std::vector<float> buffer;
            buffer.resize(std::max(buffer.size(), size_t(R) * nb));
            MatrixMap patches(buffer.data(), R, nb);
            for (int j = 0; j < nb; ++j)
            {
                const long p = p0 + j;
                const int ho = int(p % Ho);
                const int wo = int(p / Ho);
                float *dst = patches.data() + long(R) * j;
                for (int kw = 0; kw < Kw; ++kw)
                {
                    const int wi = wo * sw + kw * dw - pw;
                    for (int kh = 0; kh < Kh; ++kh, dst += Ci)
                    {
                        const int hi = ho * sh + kh * dh - ph;
                        if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                        {
                            std::memcpy(dst, x + long(Ci) * (hi + long(H) * wi),
                                        sizeof(float) * Ci);
                        }
                        else
                        {
                            std::memset(dst, 0, sizeof(float) * Ci);
                        }
                    }
                }
            }
            Y.noalias() = Wm * patches;
            bias_gelu(Y.data(), Co, nb, bias, gelu);
        });
}

void conv2d_tr_gemm(const float *x, int Ci, int H, int W, const float *w,
                    const float *bias, int Co, int Kh, int sh, float *y, int Ho,
                    bool gelu)
{
    const ConstMatrixMap Wm(w, Ci, long(Co) * Kh);
    const long Nin = long(H) * W, Nout = long(Ho) * W;
    parallel_chunks(Nout, POSITIONS_PER_BLOCK, [&](long p0, long p1)
                    { std::fill(y + Co * p0, y + Co * p1, 0.0f); });

    // Neighbouring input positions add to the same outputs, so neighbouring
    // blocks can't run at the same time: first the even ones, then the odd.
    const int blocks = int((Nin + POSITIONS_PER_BLOCK - 1) / POSITIONS_PER_BLOCK);
    for (int odd = 0; odd < 2; ++odd)
    {
        parallel_for(
            (blocks + 1 - odd) / 2,
            [&](int i)
            {
                const long p0 = long(2 * i + odd) * POSITIONS_PER_BLOCK;
                const int nb = int(std::min<long>(POSITIONS_PER_BLOCK, Nin - p0));
                thread_local std::vector<float> buffer;
                buffer.resize(std::max(buffer.size(), size_t(Co) * Kh * nb));
                // contributions of each input position to its Kh outputs
                MatrixMap G(buffer.data(), long(Co) * Kh, nb);
                G.noalias() = Wm.transpose() * ConstMatrixMap(x + Ci * p0, Ci, nb);
                for (int j = 0; j < nb; ++j)
                {
                    const long p = p0 + j;
                    // the Kh outputs are contiguous
                    Eigen::Map<Eigen::VectorXf>(
                        y + Co * (p % H * sh + Ho * (p / H)), long(Co) * Kh) +=
                        G.col(j);
                }
            });
    }
    parallel_chunks(Nout, POSITIONS_PER_BLOCK, [&](long p0, long p1)
                    { bias_gelu(y + Co * p0, Co, p1 - p0, bias, gelu); });
}

void conv1d_batched(const float *x, int A, int Ci, int L, const float *w,
                    const float *bias, int Co, int K, int s, int p, int d,
                    float *y, int Lo, bool gelu)
{
    const Eigen::Map<const Eigen::RowVectorXf> b(bias, Co);
    const auto step = [&](int lo)
    {
        MatrixMap Y(y + long(A) * Co * lo, A, Co);
        const int li0 = lo * s - p;
        if (d == 1 && li0 >= 0 && li0 + K <= L)
        {
            // the K taps' (A x Ci) blocks are contiguous: one product
            Y.noalias() = ConstMatrixMap(x + long(A) * Ci * li0, A, long(Ci) * K) *
                          ConstMatrixMap(w, Co, long(Ci) * K).transpose();
        }
        else
        {
            Y.setZero();
            for (int k = 0; k < K; ++k)
            {
                const int li = li0 + k * d;
                if (li < 0 || li >= L)
                    continue;
                Y.noalias() +=
                    ConstMatrixMap(x + long(A) * Ci * li, A, Ci) *
                    ConstMatrixMap(w + long(Co) * Ci * k, Co, Ci).transpose();
            }
        }
        Y.rowwise() += b;
        if (gelu)
        {
            gelu_inplace(Y.array());
        }
    };
    parallel_chunks(Lo, 1 + Lo / 48,
                    [&](long from, long to)
                    {
                        for (long lo = from; lo < to; ++lo)
                            step(int(lo));
                    });
}

} // namespace demucscpp::detail
