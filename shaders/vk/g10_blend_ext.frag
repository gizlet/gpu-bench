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
void main() {
    float ph = u.uParams.x;
    float fk = u.uParams.y;
    if (u.uParams.z > 0.5) {
        vec3 s1 = vec3(
            0.25 + 0.40 * (0.5 + 0.5 * cos(vUv.x * 4.2 - fk * 0.7 + ph)),
            0.25 + 0.40 * (0.5 + 0.5 * sin(vUv.y * 4.8 + fk * 0.6)),
            0.25 + 0.40 * (0.5 + 0.5 * cos((vUv.x + vUv.y) * 3.2 - fk * 0.5))
        );
        fragOut = vec4(s1, 1.0);
    } else {
        vec4 s0 = vec4(
            0.14 + 0.18 * (0.5 + 0.5 * sin(vUv.x * 5.0 + fk * 0.9 + ph)),
            0.12 + 0.16 * (0.5 + 0.5 * cos(vUv.y * 4.5 + fk * 1.1 + ph * 0.7)),
            0.10 + 0.14 * (0.5 + 0.5 * sin((vUv.x + vUv.y) * 3.8 + fk * 0.7)),
            0.35 + 0.30 * (0.5 + 0.5 * cos((vUv.x - vUv.y) * 4.0 + fk * 0.8))
        );
        fragOut = s0;
    }
}
