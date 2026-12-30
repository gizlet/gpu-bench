#version 450
// One instance for each query: the result of the query gives its color.
layout(location = 0) in ivec2 aPos;
layout(location = 1) in uint aSeen;
layout(location = 0) flat out vec4 vColor;
void main() {
    vec2 p = vec2(aPos) + vec2(float(gl_InstanceIndex % 16), float(gl_InstanceIndex / 16)) * vec2(40.0, 30.0);
    vColor = aSeen != 0u ? vec4(32.0, 224.0, 64.0, 255.0) / 255.0 : vec4(224.0, 32.0, 96.0, 255.0) / 255.0;
    gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, 0.0, 1.0);
}
