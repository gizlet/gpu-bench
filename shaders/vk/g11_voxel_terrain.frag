#version 450
// G11.8 voxel_compact_instanced terrain FS: flat tile varying, atlas lookup, cutout discard.
layout(location = 0) flat in vec2 vTile;
layout(location = 1) flat in float vCutout;
layout(location = 2) in vec2 vLocalUv;
layout(location = 3) in float vLight;

layout(set = 0, binding = 0) uniform DummyUbo {
    vec4 uPad;
} u;
layout(set = 0, binding = 1) uniform texture2D tAtlas;
layout(set = 0, binding = 9) uniform sampler sNearest;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 ti = clamp(floor(vLocalUv * 8.0), vec2(0.0), vec2(7.0));
    vec2 auv = (vTile * 8.0 + ti + 0.5) / 64.0;
    vec4 tc = texture(sampler2D(tAtlas, sNearest), auv);
    if (vCutout > 0.5 && tc.a < 0.5) {
        discard;
    }
    float lit = 0.35 + 0.65 * vLight;
    fragOut = vec4(tc.rgb * lit, 1.0);
}
