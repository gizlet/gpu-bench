#version 450
// A descriptor set with a color and a texture of 16 by 16 texels.
layout(set = 0, binding = 0) uniform Color {
    vec4 color;
} u;
layout(set = 0, binding = 1) uniform texture2D tTex;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = texture(sampler2D(tTex, sTex), gl_FragCoord.xy / 16.0) * u.color * vColor;
}
