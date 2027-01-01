#version 450
layout(binding = 0) uniform sampler2D s;
layout(location = 0) out vec4 color;
void main() {
    color = vec4(texelFetch(s, ivec2(gl_FragCoord.xy), 0).rgb * 0.5, 1.0);
}
