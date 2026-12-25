#version 450
layout(location = 0) flat in vec3 vColor;
layout(location = 0) out vec4 fragOut;

void main() {
    fragOut = vec4(vColor, 1.0);
}
