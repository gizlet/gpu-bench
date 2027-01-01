#version 450
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 color;
void main() {
    color = vColor;
    gl_FragDepth = vColor.r > 0.5 ? 1.5 : -0.5;
}
