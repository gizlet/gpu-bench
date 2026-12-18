#version 450
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aHalfOff;
layout(location = 2) in vec4 aInstColor;
layout(location = 3) in vec4 aPairTint;
layout(set = 0, binding = 0, std140) uniform InstUbo {
    vec4 uPairTable[48];
    vec4 uFlags; // x = 1.0 if hardware divisor=2 active, 0.0 if shader fallback
} u;
layout(location = 0) flat out vec3 vColor;
void main() {
    int iid = int(gl_InstanceIndex);
    int vid = int(gl_VertexIndex);
    int col = iid % 12;
    int row = iid / 12;
    vec2 cellCenter = vec2((float(col) + 0.5) / 12.0 * 2.0 - 1.0, (float(row) + 0.5) / 8.0 * 2.0 - 1.0);
    vec2 cellHalf = vec2(0.85 / 12.0, 0.85 / 8.0);
    vec2 local = aPos + aHalfOff + vec2(0.0, float(vid & 1) * 0.0001);
    vec2 p = cellCenter + local * cellHalf;
    vec3 tint = (u.uFlags.x > 0.5) ? aPairTint.rgb : u.uPairTable[iid / 2].rgb;
    float idBias = float(iid % 6) * 0.04;
    vColor = clamp(aInstColor.rgb * tint + vec3(idBias, 0.02, 0.0), 0.0, 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
