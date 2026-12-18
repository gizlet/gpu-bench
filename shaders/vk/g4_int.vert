#version 450
layout(location = 0) in vec2 aPos;
layout(location = 1) in ivec4 aCell;
layout(location = 0) flat out ivec4 vFlatInt;
void main() {
    vFlatInt = aCell;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
