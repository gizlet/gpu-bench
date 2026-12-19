#version 450
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec3 aColor;
layout(set = 0, binding = 0) uniform FgSceneUbo {
    vec4 uParams; // x = phase
} u;
layout(location = 0) out vec3 vColor;
void main() {
    float ph = u.uParams.x;
    vec3 n = normalize(aNrm);
    float lit = 0.30 + 0.70 * max(n.z, 0.0);
    // Subtle phase modulation only on non-flat tilted pyramid faces (n.z < 0.99)
    float jitter = (n.z < 0.99) ? (0.04 * sin(ph + aPos.x * 6.0)) : 0.0;
    vColor = clamp(aColor * lit + vec3(jitter), 0.0, 1.0);
    gl_Position = vec4(aPos, 1.0);
}
