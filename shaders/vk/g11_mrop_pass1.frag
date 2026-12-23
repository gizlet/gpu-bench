#version 450
// @combined_samplers
// G11.7 multisampler_dynamic_rop Pass 1 FS: 3 COMBINED_IMAGE_SAMPLER bindings
// (bindings 1, 2 = 2D; binding 3 = 1-layer 2D_ARRAY) alongside dynamic UBO at binding 0.
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform MropUbo {
    vec4 uParams; // x = texel shift (0 on probe), y = mode (0 base, 1 overlay)
    vec4 uExtra;
} u;
layout(set = 0, binding = 1) uniform texture2D tA;
layout(set = 0, binding = 2) uniform texture2D tB;
layout(set = 0, binding = 3) uniform texture2DArray tArr;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = floor(gl_FragCoord.xy) + vec2(u.uParams.x, 0.0);
    vec3 col;
    if (u.uParams.y < 0.5) {
        vec3 ca = texture(sampler2D(tA, sTex), (mod(p, 128.0) + 0.5) / 128.0).rgb;
        vec3 cb = texture(sampler2D(tB, sTex), (mod(p + vec2(19.0, 31.0), 128.0) + 0.5) / 128.0).rgb;
        vec3 cc = texture(sampler2DArray(tArr, sTex), vec3((mod(p + vec2(41.0, 13.0), 128.0) + 0.5) / 128.0, 0.0)).rgb;
        col = ca * 0.45 + cb * 0.35 + cc * 0.20;
    } else {
        vec3 ca = texture(sampler2D(tA, sTex), (mod(p + vec2(59.0, 17.0), 128.0) + 0.5) / 128.0).rgb;
        vec3 cb = texture(sampler2D(tB, sTex), (mod(p + vec2(7.0, 67.0), 128.0) + 0.5) / 128.0).rgb;
        vec3 cc = texture(sampler2DArray(tArr, sTex), vec3((mod(p + vec2(83.0, 29.0), 128.0) + 0.5) / 128.0, 0.0)).rgb;
        col = ca * 0.35 + cb * 0.45 + cc * 0.20;
    }
    fragOut = vec4(clamp(col, 0.0, 1.0), 1.0);
}
