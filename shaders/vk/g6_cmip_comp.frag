#version 450
// G6.4 compact_tex_fbo_mip 4-quadrant composite FS sampling mip levels 0..3.
layout(location = 0) in vec2 vUv;

layout(set = 0, binding = 0) uniform CompUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tR8;
layout(set = 0, binding = 2) uniform texture2D tRg8;
layout(set = 0, binding = 3) uniform texture2D t565;
layout(set = 0, binding = 4) uniform texture2D tSrgb;
layout(set = 0, binding = 9) uniform sampler sMip;

layout(location = 0) out vec4 fragOut;

void main() {
    vec2 fpx = floor(vUv * vec2(640.0, 480.0));
    float qx = (fpx.x >= 320.0) ? 1.0 : 0.0;
    float qy = (fpx.y >= 240.0) ? 1.0 : 0.0;
    float lod = qy * 2.0 + qx;
    vec2 lpx = mod(fpx, vec2(320.0, 240.0));
    float scale = exp2(lod);
    float mipSz = 128.0 / scale;
    vec2 tid = mod(floor(lpx / scale), vec2(mipSz));
    vec2 uv = (tid + 0.5) / mipSz;

    float rF = textureLod(sampler2D(tR8, sMip), uv, lod).r;
    vec2 rgF = textureLod(sampler2D(tRg8, sMip), uv, lod).rg;
    vec3 c565 = textureLod(sampler2D(t565, sMip), uv, lod).rgb;
    vec3 srgbF = textureLod(sampler2D(tSrgb, sMip), uv, lod).rgb;

    vec3 outCol = vec3(
        0.45 * rF + 0.30 * c565.r + 0.25 * srgbF.r,
        0.45 * rgF.g + 0.30 * c565.g + 0.25 * srgbF.g,
        0.45 * c565.b + 0.30 * rgF.r + 0.25 * srgbF.b
    );
    fragOut = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}
