#pragma once
// Global random number generator used by randn/rand/uniform, initialisers and
// dropout. Seeding makes every run reproducible.

#include <cstdint>
#include <random>

namespace tt {

void manual_seed(uint64_t seed);
std::mt19937_64& generator();

}  // namespace tt
