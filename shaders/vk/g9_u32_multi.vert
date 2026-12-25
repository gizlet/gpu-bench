#version 450
// G9.3 u32_index_multivbo_fmt VS: 4 SoA VBOs (f16x4, snorm16x4, unorm16x2, instanced unorm8x4).
layout(location = 0) in vec4 aPosScale;
layout(location = 1) in vec4 aNrmTan;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aInstColor;

layout(set = 0, binding = 0, std140) uniform MultiUbo {
    vec4 uParams; // x = phase
} u;

layout(location = 0) flat out vec3 vColor;

void main() {
    int iid = int(gl_InstanceIndex);
    float sx = float(iid % 8) * 80.0 + 8.0 + aPosScale.x * aPosScale.w;
    float sy = float(iid / 8) * 60.0 + 6.0 + aPosScale.y * aPosScale.w;
    vec3 nrm = clamp(aNrmTan.xyz * 0.5 + 0.5, 0.0, 1.0);
    float tanM = clamp(aNrmTan.w * 0.5 + 0.5, 0.0, 1.0);
    float ph = u.uParams.x;
    vec3 base = vec3(
        0.45 * aInstColor.r + 0.35 * aUv.x + 0.20 * nrm.x + ph,
        0.45 * aInstColor.g + 0.35 * aUv.y + 0.20 * nrm.y - 0.5 * ph,
        0.45 * aInstColor.b + 0.25 * tanM + 0.15 * nrm.z + 0.15 * aInstColor.a + 0.25 * ph
    );
    vColor = clamp(base, 0.0, 1.0);
    gl_Position = vec4(sx / 320.0 - 1.0, sy / 240.0 - 1.0, aPosScale.z, 1.0);
}
