#version 450
// Eight texels from pixel to pixel one way, one texel the other way.
layout(binding = 0) uniform sampler2D s;
layout(location = 0) out vec4 color;
void main() {
    color = texture(s, gl_FragCoord.xy * vec2(8.0, 1.0) / 128.0);
}
