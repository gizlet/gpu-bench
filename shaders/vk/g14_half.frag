#version 450
// Every second pixel of a picture.
layout(set = 0, binding = 1) uniform texture2D tFull;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = vec4(texelFetch(sampler2D(tFull, sAny), ivec2(gl_FragCoord.xy) * 2, 0).rgb, 1.0);
}
