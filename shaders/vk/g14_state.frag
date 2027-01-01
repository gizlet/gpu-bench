#version 450
// A texture in a rectangle, once or several times.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 times;
} pc;
layout(set = 0, binding = 1) uniform texture2D tAny;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 uv = (gl_FragCoord.xy - pc.rect.xy) / pc.rect.zw;
    fragOut = vec4(texture(sampler2D(tAny, sAny), uv * pc.times.x).rgb, 1.0);
}
