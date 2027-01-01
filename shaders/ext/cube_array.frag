#version 450
layout(binding = 0) uniform samplerCubeArray s;
layout(location = 0) out vec4 color;
void main() {
    color = textureLod(s, vec4(0.0, -1.0, 0.0, 1.0), 0.0);
}
