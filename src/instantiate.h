#pragma once
// Internal: explicit instantiation of op templates for float and double.

#define TT_INSTANTIATE(MACRO) \
    MACRO(float)              \
    MACRO(double)
