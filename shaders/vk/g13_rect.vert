#version 450
// Rectangles in pixels, all at one depth.
layout(push_constant) uniform Push {
    float z;
} pc;
layout(location = 0) in ivec2 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) flat out vec4 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(float(aPos.x) / 320.0 - 1.0, float(aPos.y) / 240.0 - 1.0, pc.z, 1.0);
}
