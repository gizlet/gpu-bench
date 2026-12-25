#version 450
// G11.7 multisampler_dynamic_rop VS: simple 2D vertex for TRIANGLE_FAN draws.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 0) out vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
