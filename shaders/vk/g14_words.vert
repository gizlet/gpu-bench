#version 450
// A square for each instance, in the color that the compute shaders left for it.
layout(location = 0) in vec4 aColor;
layout(location = 0) flat out vec4 vColor;
void main() {
    vec2 corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1));
    vec2 p = vec2(float(gl_InstanceIndex % 32), float(gl_InstanceIndex / 32)) * 20.0 + 2.0 + corner * 16.0;
    vColor = vec4(aColor.rgb, 1.0);
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.0, 1.0);
}
