#version 450
layout(location = 0) in vec3 vTint;
layout(location = 0) out vec4 frag;
void main() {
    frag = vec4(vTint, 1.0);
}
