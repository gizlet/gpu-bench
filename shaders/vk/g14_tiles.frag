#version 450
// Texels of a texture in a rectangle of the screen.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 map; // texels from pixel to pixel, the first one, and the size of the texture
} pc;
layout(set = 0, binding = 1) uniform texture2D tAny;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 texel = floor((floor(gl_FragCoord.xy) - pc.rect.xy) * pc.map.x) + pc.map.y;
    fragOut = vec4(texture(sampler2D(tAny, sAny), (texel + 0.5) / pc.map.zw).rgb, 1.0);
}
