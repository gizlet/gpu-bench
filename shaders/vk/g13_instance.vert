#version 450
// A shape in the cell and the color of its instance.
layout(push_constant) uniform Push {
    vec4 tint;
} pc;
layout(location = 0) in ivec2 aPos;
layout(location = 1) in ivec2 aCell;
layout(location = 2) in vec4 aColor;
layout(location = 0) flat out vec4 vColor;
void main() {
    vec2 p = vec2(aPos) + vec2(aCell) * 20.0 + 10.0;
    vColor = aColor * pc.tint;
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.0, 1.0);
}
