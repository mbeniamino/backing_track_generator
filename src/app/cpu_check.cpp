// Built for a CPU level above baseline x86-64 (BTG_ARCH, e.g. x86-64-v3), the
// app would die of SIGILL on an older CPU. This check runs before any other
// code (a high-priority constructor) and is itself compiled for baseline
// x86-64, so it can say why instead.

#include <cstdio>
#include <cstdlib>

namespace {

__attribute__((constructor(101))) void checkCpu()
{
    __builtin_cpu_init();
    if (!__builtin_cpu_supports(BTG_REQUIRED_ARCH)) {
        std::fputs("This build of Benji's Backing Track Generator needs an " BTG_REQUIRED_ARCH
                   " CPU (AVX2: most x86 CPUs since 2013-2015). It can be built from source for "
                   "older CPUs (BTG_ARCH=).\n",
                   stderr);
        std::exit(1);
    }
}

} // namespace
