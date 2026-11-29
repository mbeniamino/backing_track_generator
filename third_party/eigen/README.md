# Eigen (partial copy)

Header-only linear algebra library, [eigen.tuxfamily.org](https://eigen.tuxfamily.org),
from [gitlab.com/libeigen/eigen](https://gitlab.com/libeigen/eigen), commit
`dd8c71e62852b2fe429edb6682ac91fd1c578a26` (2023-11-23), the commit demucs.cpp
pins. Unmodified.

Eigen is primarily licensed under the MPL-2.0 (`COPYING.MPL2`); some files
contain code under BSD (`COPYING.BSD`) or Apache-2.0 (`COPYING.APACHE`)
terms, as noted in their headers. See `COPYING.README`. These files remain
under their own licenses within this MIT-licensed project.

Copied: the `Eigen/` tree, and from `unsupported/Eigen/` the `CXX11/Tensor`,
`CXX11/ThreadPool`, `FFT`, `MatrixFunctions` and `SpecialFunctions` modules
(with their `src/` directories). Not copied: the other unsupported modules
(including `LevenbergMarquardt`, under the MINPACK license), tests, docs,
benchmarks, BLAS/LAPACK sources. The build defines `EIGEN_MPL2_ONLY`.
