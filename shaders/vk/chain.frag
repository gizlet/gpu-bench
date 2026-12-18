#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform ChainUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uSample01; // xy = uv1, zw = uv2
    vec4 uSample2S; // xy = uv3, zw = unused
    vec4 uSeqMix;   // xyz = seq_mix
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tPrev;
layout(set = 0, binding = 9) uniform sampler sPrev;
layout(location = 0) out vec4 fragOut;
void main() {
    vec3 prev = texture(sampler2D(tPrev, sPrev), vec2(4.5 / 640.0, 4.5 / 480.0)).rgb;
    vec3 p1 = texture(sampler2D(tPrev, sPrev), u.uSample01.xy).rgb;
    vec3 p2 = texture(sampler2D(tPrev, sPrev), u.uSample01.zw).rgb;
    vec3 p3 = texture(sampler2D(tPrev, sPrev), u.uSample2S.xy).rgb;
    vec3 fold = fract(prev * 0.53 + p1 * 0.17 + p2 * 0.19 + p3 * 0.23 + u.uSeqMix.xyz);
    fragOut = vec4(0.12 + 0.82 * fold, 1.0);
}
