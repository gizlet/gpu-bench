#version 450
// Two large pictures, one and a half texels for each pixel.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 shift;
} pc;
layout(set = 0, binding = 1) uniform texture2D tFar;
layout(set = 0, binding = 2) uniform texture2D tNear;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 uv = (gl_FragCoord.xy * 1.5 + pc.shift.xy) / vec2(1024.0, 768.0);
    vec3 far = texture(sampler2D(tFar, sAny), uv).rgb;
    vec3 near = texture(sampler2D(tNear, sAny), uv).rgb;
    fragOut = vec4((far + near) * 0.5, 1.0);
}
