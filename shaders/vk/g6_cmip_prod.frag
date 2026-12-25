#version 450
// G6.4 compact_tex_fbo_mip producer FS for R8, RG8, and RGB565 FBO attachments.
layout(location = 0) in vec2 vUv;

layout(set = 0, binding = 0) uniform ProdUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = mode (0=r8, 1=rg8, 2=rgb565)
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tA;
layout(set = 0, binding = 2) uniform texture2D tB;
layout(set = 0, binding = 9) uniform sampler sNearest;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = (floor(vUv * 128.0) + 0.5) / 128.0;
    vec4 a = texture(sampler2D(tA, sNearest), p);
    vec4 b = texture(sampler2D(tB, sNearest), p);
    if (u.uParams.x < 0.5) {
        fragOut = vec4(a.r, 0.0, 0.0, 1.0);
    } else if (u.uParams.x < 1.5) {
        fragOut = vec4(a.r, a.g, 0.0, 1.0);
    } else {
        fragOut = vec4(a.r, b.g * b.a, a.b, 1.0);
    }
}
