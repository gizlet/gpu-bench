#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform BitUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = seed
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    uint cx = uint(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    uint cy = uint(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    uint id = cy * 4u + cx;
    uint seed = uint(u.uParams.x + 0.5);
    float fval = 0.375 + float(id) * 0.125 + float(seed & 7u) * 0.0625;
    uint bits = floatBitsToUint(fval);
    int neg = -1024 - int(id) * 197;
    int ashr = neg >> 3;
    bits = (bits ^ 0x5A3C96F1u) & 0xFFFFFFFFu;
    bits = (bits >> 5u) | ((bits & 0x1Fu) << 27u);
    bits = bits ^ (~uint(ashr));
    uint safe_bits = 0x3F800000u | (bits & 0x007FFFFFu);
    float rt = uintBitsToFloat(safe_bits);
    uint rt_bits = floatBitsToUint(rt + 0.5);
    uint mix_u = bits ^ rt_bits ^ (id * 0x9E3779B9u);
    vec4 raw = vec4(
        float(mix_u & 255u) / 255.0,
        float((mix_u >> 8u) & 255u) / 255.0,
        float((mix_u >> 16u) & 255u) / 255.0,
        1.0
    );
    uint packed = packUnorm4x8(raw);
    vec4 unpacked = unpackUnorm4x8(packed);
    fragOut = vec4(unpacked.rgb, 1.0);
}
