#pragma once
// Error reporting: every user-facing precondition throws tt::Error with a readable message.

#include <sstream>
#include <stdexcept>
#include <string>

namespace tt {

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace detail {
template <class... Args>
[[noreturn]] void fail(const char* file, int line, const char* cond, const Args&... args) {
    std::ostringstream os;
    if constexpr (sizeof...(Args) > 0) {
        (os << ... << args);
    } else {
        os << "check failed: " << cond;
    }
    os << " (" << file << ":" << line << ")";
    throw Error(os.str());
}
}  // namespace detail

}  // namespace tt

// TT_CHECK(cond, "message ", value, ...) throws tt::Error when cond is false.
#define TT_CHECK(cond, ...)                                                    \
    do {                                                                       \
        if (!(cond)) [[unlikely]]                                              \
            ::tt::detail::fail(__FILE__, __LINE__, #cond __VA_OPT__(, ) __VA_ARGS__); \
    } while (0)
