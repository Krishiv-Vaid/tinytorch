#include "tinytorch/random.h"

namespace tt {

std::mt19937_64& generator() {
    static std::mt19937_64 gen(0x5eed5eedULL);
    return gen;
}

void manual_seed(uint64_t seed) { generator().seed(seed); }

}  // namespace tt
