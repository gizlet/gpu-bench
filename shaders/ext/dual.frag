#version 450
layout(location = 0, index = 0) out vec4 first;
layout(location = 0, index = 1) out vec4 second;
void main() {
    first = vec4(0.1, 0.0, 0.2, 0.0);
    second = vec4(0.5, 0.25, 0.0, 1.0);
}
