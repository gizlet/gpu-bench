#version 450
// The vertices for the shaders that are compiled again and again.
layout(push_constant) uniform Push {
    vec4 rect;
} pc;
layout(set = 0, binding = 0) uniform Surface {
    mat4 turn;
    vec4 lights[4];
    vec4 a;
    vec4 b;
} u;
layout(location = 0) out vec2 vUv;
layout(location = 1) out vec3 vNormal;
// The program puts another number here each time.
const float SEED = 1234.5;
void main() {
    vec2 corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1));
    vec4 world = u.turn * vec4(corner * SEED, 1.0, 1.0);
    vUv = corner + world.xy * 0.001;
    vNormal = normalize(mat3(u.turn) * vec3(corner - 0.5, 1.0));
    vec2 p = pc.rect.xy + corner * pc.rect.zw;
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.25, 1.0);
}
