#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) in float vFog;
layout(set = 0, binding = 0) uniform RockUbo {
    mat4 uViewProj;
    vec4 uTime;
    vec4 uEye;
    vec4 uSky;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = vec4(mix(vColor, u.uSky.rgb, vFog), 1.0);
}
