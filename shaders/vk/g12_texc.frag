#version 450
// G12.3 tex_compressed: 4 ETC2 RGB8 taps + 4 ASTC 4x4 LDR taps per pixel at exact texel centers (LINEAR filter path).
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform TexcUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // y = integer texel shift (0 on probe)
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tEtc;
layout(set = 0, binding = 2) uniform texture2D tAstc;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;

vec3 tapEtc(ivec2 p, ivec2 off) {
    ivec2 t = (p + off) % ivec2(256);
    return texture(sampler2D(tEtc, sTex), (vec2(t) + 0.5) / 256.0).rgb;
}

vec3 tapAstc(ivec2 p, ivec2 off) {
    ivec2 t = (p + off) % ivec2(256);
    return texture(sampler2D(tAstc, sTex), (vec2(t) + 0.5) / 256.0).rgb;
}

void main() {
    ivec2 p = ivec2(floor(gl_FragCoord.xy)) + ivec2(int(u.uParams.y), 0);
    vec3 e = tapEtc(p, ivec2(0, 0)) + tapEtc(p, ivec2(97, 31)) + tapEtc(p, ivec2(53, 149)) + tapEtc(p, ivec2(211, 77));
    vec3 a = tapAstc(p, ivec2(13, 190)) + tapAstc(p, ivec2(150, 9)) + tapAstc(p, ivec2(71, 71)) + tapAstc(p, ivec2(230, 201));
    fragOut = vec4(e * 0.125 + a * 0.125, 1.0);
}
