// Built for a CPU level above baseline x86-64 (BTG_ARCH, e.g. x86-64-v3), the
// app would die of SIGILL (Windows: an illegal-instruction crash) on an older
// CPU. This check runs before any other code (a high-priority constructor) and
// is itself compiled for baseline x86-64, so it can say why instead: on stderr,
// and on Windows in a message box (a windowed program has no console).

#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

constexpr const char *Message =
    "This build of Benji's Backing Track Generator needs an " BTG_REQUIRED_ARCH
    " CPU (AVX2: most x86 CPUs since 2013-2015). It can be built from source for older CPUs (BTG_ARCH=).";

__attribute__((constructor(101))) void checkCpu()
{
    __builtin_cpu_init();
    if (!__builtin_cpu_supports(BTG_REQUIRED_ARCH)) {
        std::fprintf(stderr, "%s\n", Message);
#ifdef _WIN32
        MessageBoxA(nullptr, Message, "Benji's Backing Track Generator", MB_OK | MB_ICONERROR);
#endif
        std::exit(1);
    }
}

} // namespace
