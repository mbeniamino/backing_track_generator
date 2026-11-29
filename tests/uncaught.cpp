// Linked into every test: an exception escaping a test function ends the
// program (QtTest rethrows it). Say which one; and keep stdout unbuffered, so
// QtTest's log, which names the test function, is complete when a test
// crashes (on Windows an uncaught exception goes to QtTest's crash handler,
// not to std::terminate, and a buffered log is lost).

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <typeinfo>

namespace {

[[noreturn]] void onTerminate()
{
    std::fflush(stdout);
    if (const std::exception_ptr e = std::current_exception()) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception &x) {
            std::fprintf(stderr, "Uncaught exception (%s): %s\n", typeid(x).name(), x.what());
        } catch (...) {
            std::fprintf(stderr, "Uncaught exception of an unknown type\n");
        }
    } else {
        std::fprintf(stderr, "std::terminate called without an exception\n");
    }
    std::fflush(stderr);
    std::abort();
}

const bool installed = (std::setvbuf(stdout, nullptr, _IONBF, 0), std::set_terminate(onTerminate), true);

} // namespace
