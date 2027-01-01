#version 450
// What the GPU makes of a color before the CPU gets it.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 color;
} pc;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = vec4(pc.color.gb, 1.0 - pc.color.r, 1.0);
}
