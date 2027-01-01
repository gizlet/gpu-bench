#version 450
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
layout(std430, binding = 0) buffer O { uint count; };
void main() {
    atomicAdd(count, 1u);
    vColor = aColor;
    gl_Position = aPos;
}
