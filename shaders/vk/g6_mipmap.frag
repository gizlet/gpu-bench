#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform MipUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tMip;
layout(set = 0, binding = 2) uniform texture2DArray tArr;
layout(set = 0, binding = 3) uniform textureCube tCube;
layout(set = 0, binding = 9) uniform sampler sMip;
layout(set = 0, binding = 10) uniform sampler sArr;
layout(set = 0, binding = 11) uniform sampler sCube;
layout(location = 0) out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int idx = cy * 4 + cx;
    vec2 luv = fract(vUv * 4.0 + vec2(u.uParams.x * 0.1));
    vec3 c = vec3(0.0);
    if (idx == 0) {
        c = textureLod(sampler2D(tMip, sMip), luv, 0.0).rgb;
    } else if (idx == 1) {
        c = textureLod(sampler2D(tMip, sMip), luv, 1.0).rgb;
    } else if (idx == 2) {
        c = textureLod(sampler2D(tMip, sMip), luv, 2.0).rgb;
    } else if (idx == 3) {
        // Gradient of 16 texels/pixel on 32x32 texture selects mip level 4
        c = textureGrad(sampler2D(tMip, sMip), luv, vec2(0.5, 0.0), vec2(0.0, 0.5)).rgb;
    } else if (idx >= 4 && idx <= 7) {
        c = texture(sampler2DArray(tArr, sArr), vec3(luv, float(idx - 4))).rgb;
    } else if (idx == 8) {
        c = texture(samplerCube(tCube, sCube), vec3(1.0, 0.0, 0.0)).rgb;
    } else if (idx == 9) {
        c = texture(samplerCube(tCube, sCube), vec3(-1.0, 0.0, 0.0)).rgb;
    } else if (idx == 10) {
        c = texture(samplerCube(tCube, sCube), vec3(0.0, 1.0, 0.0)).rgb;
    } else if (idx == 11) {
        c = texture(samplerCube(tCube, sCube), vec3(0.0, -1.0, 0.0)).rgb;
    } else if (idx == 12) {
        c = texture(samplerCube(tCube, sCube), vec3(0.0, 0.0, 1.0)).rgb;
    } else if (idx == 13) {
        c = texture(samplerCube(tCube, sCube), vec3(0.0, 0.0, -1.0)).rgb;
    } else if (idx == 14) {
        c = texelFetch(sampler2D(tMip, sMip), ivec2(2, 2), 0).rgb;
    } else {
        c = texelFetch(sampler2D(tMip, sMip), ivec2(1, 1), 1).rgb;
    }
    fragOut = vec4(c, 1.0);
}
