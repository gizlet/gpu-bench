#version 450
// The color comes from push constants.
layout(push_constant) uniform Push {
    vec4 color;
} pc;
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = pc.color * vColor;
}
