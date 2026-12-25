#version 450
// @combined_samplers
// G11.7 multisampler_dynamic_rop Pass 2 FS: samples A8B8G8R8_PACK32 (binding 1),
// RGBA8 (binding 2), and 1-layer 2D_ARRAY view of offscreen FBO (binding 3).
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform MropUbo {
    vec4 uParams; // x = texel shift (0 on probe)
    vec4 uExtra;
} u;
layout(set = 0, binding = 1) uniform texture2D tA;
layout(set = 0, binding = 2) uniform texture2D tB;
layout(set = 0, binding = 3) uniform texture2DArray tOffArr;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec3 cOff = texture(sampler2DArray(tOffArr, sTex), vec3((p + 0.5) / vec2(640.0, 480.0), 0.0)).rgb;
    vec2 q = mod(p + vec2(32.0, 24.0), vec2(640.0, 480.0));
    vec3 cOff2 = texture(sampler2DArray(tOffArr, sTex), vec3((q + 0.5) / vec2(640.0, 480.0), 0.0)).rgb;
    vec2 ps = p + vec2(u.uParams.x, 0.0);
    vec3 ca = texture(sampler2D(tA, sTex), (mod(ps + vec2(11.0, 7.0), 128.0) + 0.5) / 128.0).rgb;
    vec3 cb = texture(sampler2D(tB, sTex), (mod(ps + vec2(29.0, 43.0), 128.0) + 0.5) / 128.0).rgb;
    vec3 col = clamp(cOff * 0.60 + cOff2 * 0.15 + ca * 0.15 + cb * 0.10, 0.0, 1.0);
    fragOut = vec4(col, 1.0);
}
