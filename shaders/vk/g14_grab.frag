#version 450
// What has just been copied from the screen, with other colors.
layout(push_constant) uniform Push {
    vec4 rect;
} pc;
layout(set = 0, binding = 1) uniform texture2D tAny;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    vec3 c = texture(sampler2D(tAny, sAny), (gl_FragCoord.xy - pc.rect.xy) / pc.rect.zw).rgb;
    fragOut = vec4(c.gb, 1.0 - c.r, 1.0);
}
