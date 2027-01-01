#version 450
// The right half of a point has its channels moved on by one.
layout(location = 0) flat in vec4 vColor;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = vColor.gbra;
    if (gl_PointCoord.x < 0.5) {
        fragOut = vColor;
    }
}
