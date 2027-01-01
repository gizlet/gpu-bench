#version 450
// Places in quarters of pixels.
layout(location = 0) in ivec2 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) flat out vec4 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(float(aPos.x) / 1280.0 - 1.0, float(aPos.y) / 960.0 - 1.0, 0.0, 1.0);
}
