#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform KeepUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = 0 for FBO A, 1 for FBO B scratch flush
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;

float h32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return float(x >> 8u) / 16777216.0;
}

void main() {
    if (u.uParams.x > 0.5) {
        fragOut = vec4(0.15, 0.25, 0.35, 1.0);
        return;
    }
    uint cx = uint(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    uint cy = uint(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    uint idx = cy * 4u + cx;
    float r = (55.0 + 170.0 * h32(idx * 29u + 1u)) / 255.0;
    float g = (55.0 + 170.0 * h32(idx * 43u + 2u)) / 255.0;
    float b = (55.0 + 170.0 * h32(idx * 61u + 3u)) / 255.0;
    fragOut = vec4(r, g, b, 1.0);
}
