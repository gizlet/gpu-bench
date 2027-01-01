#version 450
// What throws shadows, in texels of the map. No fragment shader follows.
layout(location = 0) in vec3 aPos;
void main() {
    gl_Position = vec4(aPos.xy / 512.0 - 1.0, aPos.z, 1.0);
}
