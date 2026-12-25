#version 450
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec4 aFirst;
layout(location = 4) in vec4 aSecond;
layout(location = 0) out vec3 vTint;
void main() {
    vTint = (vec3(aUv, aPos.z) + aColor.rgb + aFirst.rgb + aSecond.rgb) * 0.25;
    gl_Position = vec4(aPos.xy, 0.5, 1.0);
}
