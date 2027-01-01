#version 450
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 color;
} pc;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = pc.color;
}
