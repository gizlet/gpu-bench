#version 450
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aBoneIdx;
layout(location = 4) in vec4 aBoneW;
layout(set = 0, binding = 0, std140) uniform UberUbo {
    mat4 uBones[16];
    vec4 uTileRect;    // xy = ndc center, zw = ndc half-size
    vec4 uParams;      // x = phase, y = tile_id, z = fog_density, w = tile_tint
    ivec4 uFlags;      // x = runtime feature bitmask
    vec4 uLightPos[3];
    vec4 uLightCol[3];
} u;
layout(location = 0) out vec4 vWorldPos;
layout(location = 1) out vec4 vNormFog;
layout(location = 2) out vec4 vUvDiff;
layout(location = 3) out vec4 vSpecTint;
void main() {
    vec4 sp = vec4(aPos, 1.0);
    vec3 sn = normalize(aNrm);
    if ((u.uFlags.x & 1) != 0) {
        int b0 = int(aBoneIdx.x);
        int b1 = int(aBoneIdx.y);
        int b2 = int(aBoneIdx.z);
        int b3 = int(aBoneIdx.w);
        mat4 skin = u.uBones[b0] * aBoneW.x
                  + u.uBones[b1] * aBoneW.y
                  + u.uBones[b2] * aBoneW.z
                  + u.uBones[b3] * aBoneW.w;
        sp = skin * vec4(aPos, 1.0);
        sn = normalize(mat3(skin) * aNrm);
    }
    vec3 wpos = vec3(sp.x + u.uTileRect.x * 0.5, sp.y + u.uTileRect.y * 0.5, sp.z);
    vec3 eye = vec3(0.0, 0.2, 2.5);
    vec3 toEye = eye - wpos;
    float viewDist = length(toEye);
    float fogF = clamp(exp(-viewDist * u.uParams.z), 0.0, 1.0);
    vec3 viewDir = normalize(toEye);
    vec3 l0 = normalize(u.uLightPos[0].xyz - wpos);
    vec3 l1 = normalize(u.uLightPos[1].xyz - wpos);
    float d0 = max(dot(sn, l0), 0.0);
    float d1 = max(dot(sn, l1), 0.0);
    vec3 hv0 = normalize(l0 + viewDir);

    vWorldPos = vec4(wpos, viewDist);
    vNormFog = vec4(sn, fogF);
    vUvDiff = vec4(aUv, d0, d1);
    vSpecTint = vec4(hv0, u.uParams.w);
    gl_Position = vec4(u.uTileRect.xy + sp.xy * u.uTileRect.zw, clamp(0.5 - sp.z * 0.25, 0.05, 0.95), 1.0);
}
