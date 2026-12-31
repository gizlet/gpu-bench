#version 450
// @texel_buffer
// Naga has no textureBuffer. build.rs turns this 1D texture into one.
layout(push_constant) uniform Push {
    int moved;
} pc;
layout(set = 0, binding = 0) uniform texture1D tTexels;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) / 4;
    vec4 c = texelFetch(sampler1D(tTexels, sAny), p.y * 160 + p.x, 0);
    fragOut = pc.moved != 0 ? c.gbra : c;
}
