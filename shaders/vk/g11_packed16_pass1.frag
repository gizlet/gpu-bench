#version 450
// G11.6 packed16_fbo_es2 Pass 1 FS: 3 packed 16-bit textures, mat3 column assignment, distance().
layout(location = 0) in vec2 vUv;
layout(location = 1) in vec3 vShade;
layout(location = 2) in vec3 vMeta;

layout(set = 0, binding = 0) uniform Packed16Ubo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = texel shift (0 on probe)
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D t565;
layout(set = 0, binding = 2) uniform texture2D t4444;
layout(set = 0, binding = 3) uniform texture2D t5551;
layout(set = 0, binding = 9) uniform sampler sNearest;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = floor(vUv * vec2(640.0, 480.0)) + vec2(u.uParams.x, 0.0);
    vec4 c565 = texture(sampler2D(t565, sNearest), (mod(p, 128.0) + 0.5) / 128.0);
    vec4 c4444 = texture(sampler2D(t4444, sNearest), (mod(p + vec2(37.0, 19.0), 128.0) + 0.5) / 128.0);
    vec4 c5551 = texture(sampler2D(t5551, sNearest), (mod(p + vec2(73.0, 53.0), 128.0) + 0.5) / 128.0);
    mat3 cm = mat3(1.0);
    cm[0] = vec3(0.55, 0.15, 0.10);
    cm[1] = vec3(0.10, 0.55, 0.15);
    cm[2] = vec3(0.15, 0.10, 0.55);
    vec3 mixed = cm * (c565.rgb * 0.40 + c4444.rgb * 0.35 + c5551.rgb * 0.25);
    float distUv = distance(vUv, vec2(0.5, 0.5));
    float alphaGate = c4444.a * 0.60 + c5551.a * 0.40;
    vec4 acc = vec4(mixed, alphaGate);
    acc.rgb = mix(acc.rgb, vShade, 0.35);
    acc.a = clamp(acc.r * 0.45 + acc.a * 0.35 + distUv * 0.20, 0.0, 1.0);
    acc.rgb = clamp(acc.rgb * (0.70 + 0.30 * acc.a) + vec3(0.08 * vMeta.x, 0.08 * vMeta.y, 0.08 * vMeta.z), 0.0, 1.0);
    fragOut = acc;
}
