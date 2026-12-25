#version 450
// G11.6 packed16_fbo_es2 Pass 2 FS: sample offscreen RGB565 FBO into ring target.
layout(location = 0) in vec2 vUv;

layout(set = 0, binding = 0) uniform Packed16Ubo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tFbo565;
layout(set = 0, binding = 9) uniform sampler sNearest;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = floor(vUv * vec2(640.0, 480.0));
    vec3 a = texture(sampler2D(tFbo565, sNearest), (p + 0.5) / vec2(640.0, 480.0)).rgb;
    vec2 q = mod(p + vec2(17.0, 11.0), vec2(640.0, 480.0));
    vec3 b = texture(sampler2D(tFbo565, sNearest), (q + 0.5) / vec2(640.0, 480.0)).rgb;
    float d = distance(vUv, vec2(0.25, 0.75));
    vec4 acc = vec4(a * 0.55 + b * 0.25, clamp(d, 0.0, 1.0));
    acc.rgb = clamp(acc.rgb + vec3(0.06 * acc.a, 0.05 * acc.r, 0.07 * acc.g) + vec3(0.08, 0.06, 0.09), 0.0, 1.0);
    acc.a = 1.0;
    fragOut = acc;
}
