#version 450
// The whole screen, from depth 0 at the left edge to 1 at the right one.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
void main() {
    gl_Position = vec4(aPos, aUv.x, 1.0);
}
