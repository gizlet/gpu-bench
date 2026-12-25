#version 450
layout(location = 0) in vec4 vWorldPos;
layout(location = 1) in vec4 vNormFog;
layout(location = 2) in vec4 vUvDiff;
layout(location = 3) in vec4 vSpecTint;
layout(set = 0, binding = 0, std140) uniform UberUbo {
    mat4 uBones[16];
    vec4 uTileRect;
    vec4 uParams;
    ivec4 uFlags;
    vec4 uLightPos[3];
    vec4 uLightCol[3];
} u;
layout(set = 0, binding = 1) uniform texture2D tAlbedo;
layout(set = 0, binding = 2) uniform texture2D tDetail;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;
void main() {
    vec3 n = normalize(vNormFog.xyz);
    vec3 wpos = vWorldPos.xyz;
    vec3 viewDir = normalize(vec3(0.0, 0.2, 2.5) - wpos);
    vec3 texA = texture(sampler2D(tAlbedo, sTex), vUvDiff.xy).rgb;
    vec3 texD = texture(sampler2D(tDetail, sTex), vUvDiff.xy).rgb;
    vec3 albedo = texA * (0.72 + 0.28 * texD);

    vec3 diffAcc = albedo * 0.14;
    vec3 specAcc = vec3(0.0);
    int fl = u.uFlags.x;
    if ((fl & 2) != 0) {
        vec3 l0 = normalize(u.uLightPos[0].xyz - wpos);
        vec3 l1 = normalize(u.uLightPos[1].xyz - wpos);
        vec3 l2 = normalize(u.uLightPos[2].xyz - wpos);
        float ndl0 = max(dot(n, l0), 0.0);
        float ndl1 = max(dot(n, l1), 0.0);
        float ndl2 = max(dot(n, l2), 0.0);
        diffAcc += albedo * u.uLightCol[0].rgb * ndl0 * 0.42;
        diffAcc += albedo * u.uLightCol[1].rgb * ndl1 * 0.42;
        diffAcc += albedo * u.uLightCol[2].rgb * ndl2 * 0.42;
        if ((fl & 4) != 0) {
            vec3 h0 = normalize(l0 + viewDir);
            vec3 h1 = normalize(l1 + viewDir);
            vec3 h2 = normalize(l2 + viewDir);
            float nh0 = max(dot(n, h0), 0.0);
            float nh1 = max(dot(n, h1), 0.0);
            float nh2 = max(dot(n, h2), 0.0);
            float p0_2 = nh0 * nh0; float p0_4 = p0_2 * p0_2; float p0_8 = p0_4 * p0_4; float p0_16 = p0_8 * p0_8; float p0_32 = p0_16 * p0_16; float p0_64 = p0_32 * p0_32;
            float p1_2 = nh1 * nh1; float p1_4 = p1_2 * p1_2; float p1_8 = p1_4 * p1_4; float p1_16 = p1_8 * p1_8; float p1_32 = p1_16 * p1_16; float p1_64 = p1_32 * p1_32;
            float p2_2 = nh2 * nh2; float p2_4 = p2_2 * p2_2; float p2_8 = p2_4 * p2_4; float p2_16 = p2_8 * p2_8; float p2_32 = p2_16 * p2_16; float p2_64 = p2_32 * p2_32;
            specAcc += u.uLightCol[0].rgb * (p0_16 * 0.38 + p0_64 * 0.28);
            specAcc += u.uLightCol[1].rgb * (p1_16 * 0.38 + p1_64 * 0.28);
            specAcc += u.uLightCol[2].rgb * (p2_16 * 0.38 + p2_64 * 0.28);
        }
    }
    vec3 rimV = vec3(0.0);
    if ((fl & 4) != 0) {
        float r1 = clamp(1.0 - max(dot(n, viewDir), 0.0), 0.0, 1.0);
        float rf = r1 * r1 * r1;
        rimV = vec3(rf * 0.35, rf * 0.55, rf * 0.85);
    }

    vec3 col = (diffAcc * (0.85 + 0.10 * vUvDiff.z + 0.05 * vUvDiff.w) + specAcc + rimV) * vSpecTint.w;
    if ((fl & 8) != 0) {
        col = mix(vec3(0.22, 0.34, 0.48), col, vNormFog.w);
    }
    if ((fl & 16) != 0) {
        mat3 grade = mat3(
            1.08, -0.03,  0.02,
            0.04,  1.05, -0.03,
           -0.04,  0.02,  1.06
        );
        vec3 g = max(grade * col, vec3(0.0));
        col = clamp((g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14), 0.0, 1.0);
    } else {
        col = clamp(col, 0.0, 1.0);
    }
    fragOut = vec4(col, 1.0);
}
