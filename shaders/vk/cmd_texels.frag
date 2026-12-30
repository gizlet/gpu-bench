#version 450
// @texel_buffer
// Shows the first 256 texels of a buffer as 16 by 16 pixels.
layout(set = 0, binding = 0) uniform texture1D tTexels;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 fragOut;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    fragOut = texelFetch(sampler1D(tTexels, sAny), p.y * 16 + p.x, 0) * vColor;
}
