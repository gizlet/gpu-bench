#version 450
// The pattern that all later tiles come from.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 shift;
} pc;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    fragOut = vec4(p.x * 3.0, p.y * 3.0, p.x + p.y + pc.shift.x, 255.0) / 255.0;
}
