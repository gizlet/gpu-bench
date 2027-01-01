#version 450
layout(set = 0, binding = 0) uniform Block {
    vec4 color;
    vec4 rect;
    vec4 more[6];
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = u.color + u.more[5] * 0.5;
}
