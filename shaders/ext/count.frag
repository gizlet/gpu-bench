#version 450
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 color;
layout(std430, binding = 0) buffer O { uint count; };
void main() {
    atomicAdd(count, 1u);
    color = vColor;
}
