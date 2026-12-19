#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform BlendExtUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase, y = layer k, z = 0 for src0 / 1 for src1
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
float tri(float t) { return 1.0 - abs(fract(t) * 2.0 - 1.0); }
void main() {
    float ph = u.uParams.x;
    float fk = u.uParams.y;
    if (u.uParams.z > 0.5) {
        vec3 s1 = vec3(
            0.25 + 0.40 * tri(vUv.x * 0.67 - fk * 0.11 + ph * 0.16 + 0.25),
            0.25 + 0.40 * tri(vUv.y * 0.76 + fk * 0.10),
            0.25 + 0.40 * tri((vUv.x + vUv.y) * 0.51 - fk * 0.08 + 0.25)
        );
        fragOut = vec4(s1, 1.0);
    } else {
        vec4 s0 = vec4(
            0.14 + 0.18 * tri(vUv.x * 0.8 + fk * 0.14 + ph * 0.16),
            0.12 + 0.16 * tri(vUv.y * 0.72 + fk * 0.17 + ph * 0.11 + 0.25),
            0.10 + 0.14 * tri((vUv.x + vUv.y) * 0.6 + fk * 0.11),
            0.35 + 0.30 * tri((vUv.x - vUv.y) * 0.64 + fk * 0.13 + 0.25)
        );
        fragOut = s0;
    }
}
