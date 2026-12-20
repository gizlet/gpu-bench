#version 450
// G11.4 fbo_feedback_atlas: grid vertex with per-pass source shift.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
layout(set = 0, binding = 0) uniform AtlasUbo {
    vec4 uK;
    vec4 uShift;
} u;
layout(location = 0) out vec2 vUv;
void main() {
    vUv = aUv + u.uShift.xy;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
