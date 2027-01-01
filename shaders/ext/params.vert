#version 450
#extension GL_ARB_shader_draw_parameters : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
void main() {
    bool right = gl_BaseVertexARB == 6 && gl_BaseInstanceARB == 2 && gl_DrawIDARB == 0 && gl_InstanceIndex == 2;
    vColor = right ? aColor : vec4(1.0, 0.0, 0.0, 1.0);
    gl_Position = aPos;
}
