#include "tinytorch/dtype.h"

#include <cmath>

namespace tt {

namespace {
struct Info {
    DType d;
    size_t size;
    const char* name;
};
constexpr Info kInfo[] = {{DType::F64, 8, "F64"}, {DType::F32, 4, "F32"}, {DType::F16, 2, "F16"}, {DType::BF16, 2, "BF16"},
                          {DType::I64, 8, "I64"}, {DType::I32, 4, "I32"}, {DType::I16, 2, "I16"}, {DType::I8, 1, "I8"},
                          {DType::U8, 1, "U8"},   {DType::Bool, 1, "BOOL"}};
}  // namespace

size_t dtype_size(DType d) { return kInfo[int(d)].size; }
const char* dtype_name(DType d) { return kInfo[int(d)].name; }
bool parse_dtype(const std::string& s, DType& out) {
    for (auto& i : kInfo)
        if (s == i.name) {
            out = i.d;
            return true;
        }
    return false;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 0x3ffu;
    if (exp == 31) return std::bit_cast<float>(sign | 0x7f800000u | (man << 13));
    if (exp == 0) {  // zero or subnormal: man * 2^-24 is exact in float
        const float v = std::ldexp(float(man), -24);
        return sign ? -v : v;
    }
    return std::bit_cast<float>(sign | ((exp + 112) << 23) | (man << 13));
}

uint16_t float_to_half(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return uint16_t(sign | 0x7e00u | ((a >> 13) & 0x3ffu));  // NaN, payload kept
    if (a >= 0x477ff000u) return uint16_t(sign | 0x7c00u);                        // >= 65520 rounds to inf
    if (a < 0x38800000u) {
        // Below 2^-14: the result is round(|f| * 2^24) units of 2^-24.
        const float scaled = std::ldexp(std::bit_cast<float>(a), 24);
        return uint16_t(sign | uint16_t(std::nearbyint(scaled)));
    }
    const uint32_t r = a - (112u << 23);  // rebias the exponent
    const uint32_t odd = (r >> 13) & 1u;
    return uint16_t(sign | ((r + 0x0fffu + odd) >> 13));
}

uint16_t float_to_bf16(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);  // stays NaN after truncation
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace tt
