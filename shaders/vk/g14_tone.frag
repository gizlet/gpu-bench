#version 450
// Maps light without a limit to the screen: the small picture on the left, the full one on the right.
layout(set = 0, binding = 1) uniform texture2D tFull;
layout(set = 0, binding = 2) uniform texture2D tHalf;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(sampler2D(tFull, sAny), p, 0).rgb;
    if (p.x < 320) {
        c = texelFetch(sampler2D(tHalf, sAny), p / 2, 0).rgb;
    }
    fragOut = vec4(c / (1.0 + c), 1.0);
}
