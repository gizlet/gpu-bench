#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform BlendExtDualUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase, y = layer k
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0, index = 0) out vec4 fragOut0;
layout(location = 0, index = 1) out vec4 fragOut1;
void main() {
    float ph = u.uParams.x;
    float fk = u.uParams.y;
    fragOut0 = vec4(
        0.14 + 0.18 * (0.5 + 0.5 * sin(vUv.x * 5.0 + fk * 0.9 + ph)),
        0.12 + 0.16 * (0.5 + 0.5 * cos(vUv.y * 4.5 + fk * 1.1 + ph * 0.7)),
        0.10 + 0.14 * (0.5 + 0.5 * sin((vUv.x + vUv.y) * 3.8 + fk * 0.7)),
        0.35 + 0.30 * (0.5 + 0.5 * cos((vUv.x - vUv.y) * 4.0 + fk * 0.8))
    );
    fragOut1 = vec4(
        0.25 + 0.40 * (0.5 + 0.5 * cos(vUv.x * 4.2 - fk * 0.7 + ph)),
        0.25 + 0.40 * (0.5 + 0.5 * sin(vUv.y * 4.8 + fk * 0.6)),
        0.25 + 0.40 * (0.5 + 0.5 * cos((vUv.x + vUv.y) * 3.2 - fk * 0.5)),
        1.0
    );
}
