#version 450
#extension GL_ARB_shader_stencil_export : require
void main() {
    gl_FragStencilRefARB = gl_FragCoord.x < 8.0 ? 3 : 5;
}
