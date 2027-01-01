#version 450
// One color for each of 8 by 6 tiles.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 strength;
} pc;
layout(set = 0, binding = 1) uniform texture2D tAny;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 uv = (floor(gl_FragCoord.xy / 80.0) + 0.5) / vec2(8.0, 6.0);
    fragOut = vec4(texture(sampler2D(tAny, sAny), uv).rgb * pc.strength.x, 1.0);
}
