#version 450
layout(location = 0) in vec3 aPos;
layout(set = 0, binding = 0) uniform GroundUbo {
    mat4 uViewProj;
    vec4 uTime;
    vec4 uEye;
    vec4 uSky;
} u;
layout(location = 0) out vec2 vXZ;
void main() {
    vXZ = aPos.xz;
    gl_Position = u.uViewProj * vec4(aPos, 1.0);
}
