#version 450
#extension GL_EXT_terminate_invocation : require
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 color;
void main() {
    color = vColor;
    if (gl_FragCoord.x > 8.0) terminateInvocation;
}
