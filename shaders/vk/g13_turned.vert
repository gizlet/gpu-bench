#version 450
// A shape that push constants turn and move to its cell.
layout(push_constant) uniform Push {
    vec4 color;
    vec4 turn;
    ivec2 cell;
} pc;
layout(location = 0) in ivec2 aPos;
void main() {
    vec2 p = mat2(pc.turn.xy, pc.turn.zw) * vec2(aPos) + vec2(pc.cell) * 20.0 + 10.0;
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.0, 1.0);
}
