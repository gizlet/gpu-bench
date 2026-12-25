#version 450
// G6.4 compact_tex_fbo_mip SRGB8_ALPHA8 producer FS sampling RGBA16F HDR texture.
layout(location = 0) in vec2 vUv;

layout(set = 0, binding = 0) uniform SrgbUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tHdr;
layout(set = 0, binding = 9) uniform sampler sNearest;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = (floor(vUv * 64.0) + 0.5) / 64.0;
    vec3 hdr = texture(sampler2D(tHdr, sNearest), p).rgb;
    fragOut = vec4(clamp(hdr * 0.5, 0.0, 1.0), 1.0);
}
