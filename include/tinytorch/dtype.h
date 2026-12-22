#pragma once
// Element types that appear in files and quantised kernels. Autograd tensors
// are float or double (TensorT<T>); the other types exist as storage formats
// that are converted on load, or as packed integer weights (quant.h).

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tt {

enum class DType { F64, F32, F16, BF16, I64, I32, I16, I8, U8, Bool };

size_t dtype_size(DType d);
const char* dtype_name(DType d);               // safetensors spelling: "F32", "BF16", ...
bool parse_dtype(const std::string& s, DType& out);

// IEEE binary16. Conversion from float rounds to nearest even, overflows to
// infinity and produces subnormals.
float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

// bfloat16: the top half of a float. Conversion from float rounds to nearest even.
inline float bf16_to_float(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
uint16_t float_to_bf16(float f);

}  // namespace tt
