#version 450
// A rectangle from a uniform block.
layout(set = 0, binding = 0) uniform Block {
    vec4 color;
    vec4 rect;
    vec4 more[6];
} u;
void main() {
    vec2 corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1));
    vec2 p = u.rect.xy + corner * u.rect.zw;
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.25, 1.0);
}
