#version 450
layout(location = 0) in vec2 vXZ;
layout(set = 0, binding = 0) uniform GroundUbo {
    mat4 uViewProj;
    vec4 uTime;
    vec4 uEye;
    vec4 uSky;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 cell = floor(vXZ * 0.5);
    float checker = mod(cell.x + cell.y, 2.0);
    vec3 c = mix(vec3(0.16, 0.20, 0.17), vec3(0.22, 0.27, 0.21), checker);
    c *= 1.0 - 0.35 * smoothstep(10.0, 30.0, length(vXZ));
    float d = length(vec3(vXZ.x, 0.0, vXZ.y) - u.uEye.xyz);
    float fog = clamp((d - 14.0) / 26.0, 0.0, 0.85);
    fragOut = vec4(mix(c, u.uSky.rgb, fog), 1.0);
}
