#version 450
#extension GL_EXT_multiview : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
void main() {
    vColor = gl_ViewIndex == 1 ? vec4(0.0, 0.0, 1.0, 1.0) : aColor;
    gl_Position = aPos;
}
