#version 450
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
layout(set = 0, binding = 0) uniform QuadUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uExtra0;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec2 vUv;
void main() {
    vUv = aUv * u.uUvLayer.zw + u.uUvLayer.xy;
    vec2 p = aPos * u.uPosScaleBias.xy + u.uPosScaleBias.zw;
    gl_Position = vec4(p, u.uExtra3.w, 1.0);
}
