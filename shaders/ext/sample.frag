#version 450
layout(location = 0) out vec4 color;
void main() {
    color = gl_SampleID == 2 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(0.0);
}
