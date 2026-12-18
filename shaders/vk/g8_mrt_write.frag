#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform MrtUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 mrt0;
layout(location = 1) out vec4 mrt1;
layout(location = 2) out vec4 mrt2;
layout(location = 3) out vec4 mrt3;
void main() {
    float p = 0.05 * fract(u.uParams.x);
    mrt0 = vec4(0.82 - p, 0.28 + p, 0.32, 1.0);
    mrt1 = vec4(0.26 + p, 0.78 - p, 0.42, 1.0);
    mrt2 = vec4(0.30, 0.44 + p, 0.86 - p, 1.0);
    mrt3 = vec4(2.0 + p, 3.0 - p, 0.0, 1.0);
}
