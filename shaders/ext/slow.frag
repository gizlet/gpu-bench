#version 450
// The color as it is, but it takes a while: what it adds is too little to be seen.
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 color;
void main() {
    float v = vColor.r;
    for (int i = 0; i < 48; i++) v = fract(sin(v + float(i)) * 437.5);
    color = vColor + v * 1e-6;
}
