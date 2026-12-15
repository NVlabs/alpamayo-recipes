// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Small host-side helpers: errors, time, and IEEE half conversion.
#pragma once

#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace a2e {

inline std::string format(const char* fmt, ...) {
    char text[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof text, fmt, args);
    va_end(args);
    return text;
}

// Every failure in the engine is a std::runtime_error; the C API turns it into an error code and a message.
template <class... T>
[[noreturn]] inline void fail(const char* fmt, T... args) {
    throw std::runtime_error(format(fmt, args...));
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

inline uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    return bits;
}

inline float bits_float(uint32_t bits) {
    float value;
    memcpy(&value, &bits, 4);
    return value;
}

// float -> IEEE half, round to nearest even (what a cast to half does).
inline uint16_t half_bits(float value) {
    const uint32_t f = float_bits(value), sign = (f >> 16) & 0x8000u;
    const int32_t exponent = int32_t((f >> 23) & 0xff) - 127;
    uint32_t mantissa = f & 0x7fffffu;
    if (exponent == 128) return uint16_t(sign | 0x7c00u | (mantissa ? 0x200u | (mantissa >> 13) : 0));   // inf, nan
    if (exponent > 15) return uint16_t(sign | 0x7c00u);                                                    // overflow
    if (exponent >= -14) {                                                                                  // normal
        uint32_t half = uint32_t(exponent + 15) << 10 | mantissa >> 13;
        const uint32_t rest = mantissa & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (half & 1))) half++;                                      // may carry into the exponent
        return uint16_t(sign | half);
    }
    if (exponent < -25) return uint16_t(sign);                                                              // underflow to zero
    mantissa |= 0x800000u;                                                                                  // subnormal
    const int shift = -exponent - 1;                                                                        // 14 .. 24
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1), middle = 1u << (shift - 1);
    if (rest > middle || (rest == middle && (half & 1))) half++;
    return uint16_t(sign | half);
}

inline float half_value(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, exponent = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x3ffu;
    if (exponent == 31) return bits_float(sign | 0x7f800000u | mantissa << 13);
    if (exponent) return bits_float(sign | (exponent + 112) << 23 | mantissa << 13);
    if (!mantissa) return bits_float(sign);
    int e = 113;
    while (!(mantissa & 0x400u)) { mantissa <<= 1; e--; }
    return bits_float(sign | uint32_t(e) << 23 | (mantissa & 0x3ffu) << 13);
}

}   // namespace a2e
