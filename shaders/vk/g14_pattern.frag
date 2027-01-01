#version 450
// Something else for every seed, in whole bytes.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 seed;
} pc;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec3 c = vec3(7.0, 3.0, 13.0) * p.x + vec3(3.0, 11.0, 5.0) * p.y + vec3(5.0, 7.0, 3.0) * pc.seed.x;
    fragOut = vec4(mod(c, vec3(256.0)) / 255.0, 1.0);
}
