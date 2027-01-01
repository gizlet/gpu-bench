#version 450
// What the compute shaders have left in two images.
layout(set = 0, binding = 1) uniform texture2D tMixed;
layout(set = 0, binding = 2) uniform texture2D tFloats;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 mixed = texelFetch(sampler2D(tMixed, sAny), p, 0).rg;
    float number = texelFetch(sampler2D(tFloats, sAny), p, 0).r;
    fragOut = vec4(mixed, mod(number, 256.0) / 255.0, 1.0);
}
