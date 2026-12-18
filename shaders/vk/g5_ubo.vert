#version 450
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
layout(set = 0, binding = 0, std140) uniform LargeUbo {
    vec4 uHeader;
    vec3 uPalette[16];
    float uScalars[32];
    mat4 uMats[48];
    vec4 uTail[15];
} u;
layout(location = 0) out vec2 vUv;
layout(location = 1) out float vVsProbe;
void main() {
    vUv = aUv;
    int idx = int(u.uHeader.x) & 15;
    vVsProbe = u.uScalars[idx];
    gl_Position = vec4(aPos, 0.0, 1.0);
}
