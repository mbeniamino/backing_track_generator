// Part of the modified demucs.cpp copy in Backing Track Generator (not upstream):
// the convolution kernels behind the templates in conv.hpp, rewritten for
// speed. Same results as upstream's im2col + GEMM, without materialising the
// whole im2col matrix (or the mostly-zero one of the transposed convolution)
// and without shuffling tensors to and from another layout.
//
// Layouts (Eigen tensors are column-major, the first index varies fastest):
// - conv2d / conv2d_tr: x is (C, H, W): each position's channels are contiguous.
// - conv1d / conv1d_tr: x is (A, C, L), convolved along L for every a.

#include "conv.hpp"

#include <algorithm>
#include <cstring>
#include <unsupported/Eigen/SpecialFunctions>

namespace demucscpp::detail
{

namespace
{

// Output positions per block of conv2d_gemm: the block's patch matrix
// (Ci*Kh*Kw x block) stays a few MB.
constexpr int POSITIONS_PER_BLOCK = 1024;

template <typename Derived> void gelu_inplace(Eigen::ArrayBase<Derived> &&a)
{
    a = 0.5f * a * (1.0f + (a * 0.70710678118654752f).erf());
}

} // namespace

void bias_gelu(float *y, int channels, long positions, const float *bias,
               bool gelu)
{
    Eigen::Map<Eigen::MatrixXf> Y(y, channels, positions);
    Eigen::Map<const Eigen::VectorXf> b(bias, channels);
    Y.colwise() += b;
    if (gelu)
    {
        gelu_inplace(Y.array());
    }
}

void conv2d_gemm(const float *x, int Ci, int H, int W, const Eigen::MatrixXf &Wm,
                 const float *bias, int Co, int Kh, int Kw, int sh, int sw,
                 int ph, int pw, int dh, int dw, float *y, int Ho, int Wo,
                 bool gelu)
{
    const int R = Ci * Kh * Kw;
    const long N = long(Ho) * Wo;
    Eigen::Map<Eigen::MatrixXf> Y(y, Co, N);
    Eigen::MatrixXf patches(R, std::min<long>(POSITIONS_PER_BLOCK, N));

    for (long p0 = 0; p0 < N; p0 += POSITIONS_PER_BLOCK)
    {
        const int nb = int(std::min<long>(POSITIONS_PER_BLOCK, N - p0));
        for (int j = 0; j < nb; ++j)
        {
            const long p = p0 + j;
            const int ho = int(p % Ho);
            const int wo = int(p / Ho);
            float *col = patches.data() + long(R) * j;
            for (int kw = 0; kw < Kw; ++kw)
            {
                const int wi = wo * sw + kw * dw - pw;
                for (int kh = 0; kh < Kh; ++kh)
                {
                    const int hi = ho * sh + kh * dh - ph;
                    float *dst = col + (kh * Kw + kw) * Ci;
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
        Y.middleCols(p0, nb).noalias() = Wm * patches.leftCols(nb);
    }
    bias_gelu(y, Co, N, bias, gelu);
}

void conv2d_tr_gemm(const float *x, int Ci, int H, int W,
                    const Eigen::MatrixXf &WmT, const float *bias, int Co,
                    int Kh, int Kw, int sh, int sw, int ph, int pw, int dh,
                    int dw, float *y, int Ho, int Wo, bool gelu)
{
    const int K = Kh * Kw;
    const long Nin = long(H) * W;
    Eigen::Map<const Eigen::MatrixXf> X(x, Ci, Nin);
    Eigen::Map<Eigen::MatrixXf> Y(y, Co, long(Ho) * Wo);
    Y.setZero();
    Eigen::MatrixXf G(long(Co) * K, std::min<long>(POSITIONS_PER_BLOCK, Nin));

    for (long p0 = 0; p0 < Nin; p0 += POSITIONS_PER_BLOCK)
    {
        const int nb = int(std::min<long>(POSITIONS_PER_BLOCK, Nin - p0));
        // contributions of each input position to its Kh x Kw outputs
        G.leftCols(nb).noalias() = WmT * X.middleCols(p0, nb);
        for (int j = 0; j < nb; ++j)
        {
            const long p = p0 + j;
            const int hi = int(p % H);
            const int wi = int(p / H);
            const float *g = G.data() + long(Co) * K * j;
            for (int kw = 0; kw < Kw; ++kw)
            {
                const int wo = wi * sw + kw * dw - pw;
                if (wo < 0 || wo >= Wo)
                    continue;
                for (int kh = 0; kh < Kh; ++kh)
                {
                    const int ho = hi * sh + kh * dh - ph;
                    if (ho < 0 || ho >= Ho)
                        continue;
                    Y.col(ho + long(Ho) * wo) +=
                        Eigen::Map<const Eigen::VectorXf>(
                            g + (kh * Kw + kw) * Co, Co);
                }
            }
        }
    }
    bias_gelu(y, Co, long(Ho) * Wo, bias, gelu);
}

void conv1d_batched(const float *x, int A, int Ci, int L,
                    const Eigen::MatrixXf &Wstack, const float *bias, int Co,
                    int K, int s, int p, int d, float *y, int Lo, bool gelu)
{
    Eigen::Map<const Eigen::RowVectorXf> b(bias, Co);
    for (int lo = 0; lo < Lo; ++lo)
    {
        Eigen::Map<Eigen::MatrixXf> Y(y + long(A) * Co * lo, A, Co);
        const int li0 = lo * s - p;
        if (d == 1 && li0 >= 0 && li0 + K <= L)
        {
            // the K taps' (A x Ci) blocks are contiguous: one product
            Y.noalias() =
                Eigen::Map<const Eigen::MatrixXf>(x + long(A) * Ci * li0, A,
                                                  long(Ci) * K) *
                Wstack;
        }
        else
        {
            Y.setZero();
            for (int k = 0; k < K; ++k)
            {
                const int li = li0 + k * d;
                if (li < 0 || li >= L)
                    continue;
                Y.noalias() += Eigen::Map<const Eigen::MatrixXf>(
                                   x + long(A) * Ci * li, A, Ci) *
                               Wstack.middleRows(long(Ci) * k, Ci);
            }
        }
        Y.rowwise() += b;
        if (gelu)
        {
            gelu_inplace(Y.array());
        }
    }
}

} // namespace demucscpp::detail
