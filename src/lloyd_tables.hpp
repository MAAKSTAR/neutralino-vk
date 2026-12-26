#pragma once

#include <cstdint>
#include <cstring>

namespace neutralino {

inline constexpr float LLOYD3[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f
};

inline constexpr float LLOYD4[16] = {
    -2.732758f, -2.069208f, -1.618241f, -1.256414f,
    -0.942499f, -0.656881f, -0.388125f, -0.128421f,
     0.128421f,  0.388125f,  0.656881f,  0.942499f,
     1.256414f,  1.618241f,  2.069208f,  2.732758f
};

inline constexpr float LLOYD5[32] = {
    -3.276715f, -2.709236f, -2.337161f, -2.048913f, -1.807721f, -1.596595f, -1.406185f, -1.230744f,
    -1.066455f, -0.910632f, -0.761291f, -0.616906f, -0.476260f, -0.338342f, -0.202285f, -0.067310f,
     0.067310f,  0.202285f,  0.338342f,  0.476260f,  0.616906f,  0.761291f,  0.910632f,  1.066455f,
     1.230744f,  1.406185f,  1.596595f,  1.807721f,  2.048913f,  2.337161f,  2.709236f,  3.276715f
};

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x400u) == 0) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline uint32_t read_bits_le(const uint8_t* data, uint64_t bit_pos, uint32_t width) {
    uint64_t byte_i = bit_pos >> 3;
    uint32_t sh = static_cast<uint32_t>(bit_pos & 7u);
    uint32_t acc = data[byte_i];
    if (sh + width > 8u) acc |= uint32_t(data[byte_i + 1]) << 8;
    if (sh + width > 16u) acc |= uint32_t(data[byte_i + 2]) << 16;
    return (acc >> sh) & ((1u << width) - 1u);
}

} // namespace neutralino
