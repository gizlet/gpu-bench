#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform FbBaseUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
float tri(float t) { return 1.0 - abs(fract(t) * 2.0 - 1.0); }
void main() {
    float ph = u.uParams.x;
    vec3 c = vec3(
        0.16 + 0.68 * vUv.x,
        0.18 + 0.64 * vUv.y,
        0.20 + 0.56 * tri(vUv.x * 1.25 + vUv.y * 0.95 + ph * 0.5)
    );
    fragOut = vec4(clamp(c, 0.0, 1.0), 1.0);
}
