#version 450
// A rectangle in pixels, drawn as a strip of four vertices that no buffer holds.
layout(push_constant) uniform Push {
    vec4 rect;
} pc;
void main() {
    vec2 corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1));
    vec2 p = pc.rect.xy + corner * pc.rect.zw;
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.25, 1.0);
}
