#version 450
// G11.8 voxel_compact_instanced composite FS: sample offscreen 3D FBO to ring target.
layout(location = 0) in vec2 vUv;

layout(set = 0, binding = 0) uniform CompUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tScene;
layout(set = 0, binding = 9) uniform sampler sNearest;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 p = floor(vUv * vec2(640.0, 480.0));
    fragOut = vec4(texture(sampler2D(tScene, sNearest), (p + 0.5) / vec2(640.0, 480.0)).rgb, 1.0);
}
