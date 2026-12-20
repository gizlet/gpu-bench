#version 450
// G12.4 tex_3d_array_cube: per-quadrant mode (0 = 3D trilinear, 1 = 2D array, 2 = cube, 3 = shadow 3x3 PCF).
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform Tex3dUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = mode, y = integer texel shift (0 on probe)
    vec4 uOrigin; // xy = quadrant origin in framebuffer pixels
    vec4 uRefs;   // shadow compare references per 80-px column band
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture3D t3d;
layout(set = 0, binding = 2) uniform texture2DArray tArr;
layout(set = 0, binding = 3) uniform textureCube tCube;
layout(set = 0, binding = 4) uniform texture2D tShadow;
layout(set = 0, binding = 9) uniform sampler sRepeat;
layout(set = 0, binding = 10) uniform sampler sClamp;
layout(set = 0, binding = 11) uniform samplerShadow sCmp;
layout(location = 0) out vec4 fragOut;

vec3 cubeDir(int face, int i, int j) {
    float sc = (float(i) + 0.5) / 16.0 - 1.0;
    float tc = (float(j) + 0.5) / 16.0 - 1.0;
    if (face == 0) {
        return vec3(1.0, -tc, -sc);
    } else if (face == 1) {
        return vec3(-1.0, -tc, sc);
    } else if (face == 2) {
        return vec3(sc, 1.0, tc);
    } else if (face == 3) {
        return vec3(sc, -1.0, -tc);
    } else if (face == 4) {
        return vec3(sc, -tc, 1.0);
    }
    return vec3(-sc, -tc, -1.0);
}

void main() {
    ivec2 p = ivec2(floor(gl_FragCoord.xy - u.uOrigin.xy));
    int sh = int(u.uParams.y);
    int mode = int(u.uParams.x + 0.5);
    vec3 col = vec3(0.0);
    if (mode == 0) {
        for (int k = 0; k < 4; k++) {
            int tx = (p.x + 7 * k + sh) % 32;
            int ty = (p.y + 11 * k) % 32;
            int tz = (p.x / 32 + p.y / 32 + 3 * k) % 15;
            vec3 c = vec3(float(tx) + 0.75, float(ty) + 0.5, float(tz) + 1.0) / vec3(32.0, 32.0, 16.0);
            col += texture(sampler3D(t3d, sRepeat), c).rgb;
        }
        col *= 0.25;
    } else if (mode == 1) {
        for (int k = 0; k < 4; k++) {
            int tx = (p.x + 13 * k + sh) % 64;
            int ty = (p.y + 5 * k) % 64;
            int layer = (p.x / 16 + p.y / 16 + 3 * k) % 8;
            vec3 c = vec3((float(tx) + 1.0) / 64.0, (float(ty) + 0.75) / 64.0, float(layer));
            col += texture(sampler2DArray(tArr, sRepeat), c).rgb;
        }
        col *= 0.25;
    } else if (mode == 2) {
        for (int k = 0; k < 4; k++) {
            int face = (k + p.x / 40 + p.y / 40) % 6;
            int i = (p.x + 5 * k + sh) % 32;
            int j = (p.y + 9 * k) % 32;
            col += texture(samplerCube(tCube, sClamp), cubeDir(face, i, j)).rgb;
        }
        col *= 0.25;
    } else {
        int band = p.x / 80;
        float r = u.uRefs.x;
        if (band == 1) {
            r = u.uRefs.y;
        } else if (band == 2) {
            r = u.uRefs.z;
        } else if (band == 3) {
            r = u.uRefs.w;
        }
        int tx = (p.x * 2 / 5 + sh) % 128;
        int ty = p.y * 8 / 15;
        float lit = 0.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                ivec2 t = clamp(ivec2(tx + dx, ty + dy), ivec2(0), ivec2(127));
                lit += texture(sampler2DShadow(tShadow, sCmp), vec3((vec2(t) + 0.5) / 128.0, r));
            }
        }
        lit = lit / 9.0;
        col = mix(vec3(0.10, 0.12, 0.20), vec3(0.95, 0.85, 0.55), lit);
    }
    fragOut = vec4(col, 1.0);
}
