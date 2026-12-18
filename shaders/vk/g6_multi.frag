#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform MultiUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase (0.0 during probe)
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D t0;
layout(set = 0, binding = 2) uniform texture2D t1;
layout(set = 0, binding = 3) uniform texture2D t2;
layout(set = 0, binding = 4) uniform texture2D t3;
layout(set = 0, binding = 5) uniform texture2D t4;
layout(set = 0, binding = 6) uniform texture2D t5;
layout(set = 0, binding = 7) uniform texture2D t6;
layout(set = 0, binding = 8) uniform texture2D t7;
layout(set = 0, binding = 9) uniform sampler s0;
layout(set = 0, binding = 10) uniform sampler s1;
layout(set = 0, binding = 11) uniform sampler s2;
layout(set = 0, binding = 12) uniform sampler s3;
layout(set = 0, binding = 13) uniform sampler s4;
layout(set = 0, binding = 14) uniform sampler s5;
layout(set = 0, binding = 15) uniform sampler s6;
layout(set = 0, binding = 16) uniform sampler s7;
layout(location = 0) out vec4 fragOut;
void main() {
    float ph = u.uParams.x;
    vec2 px = floor(gl_FragCoord.xy);
    vec2 uv0 = (px + vec2(17.5, 29.5)) / 128.0 + vec2(ph, -ph);
    vec2 uv1 = (px + vec2(83.5, 51.5)) / 128.0 + vec2(-ph * 0.7, ph * 0.5);
    vec2 uv2 = (px + vec2(131.5, 67.5)) / 128.0 + vec2(ph * 0.3, ph * 0.8);
    vec2 uv3 = (px + vec2(211.5, 149.5)) / 128.0 + vec2(-ph * 0.4, -ph * 0.6);
    vec2 uv4 = (px - vec2(200.0, 120.0) + vec2(0.5)) / 128.0 + vec2(ph * 0.2, 0.0);
    vec2 uv5 = (px - vec2(320.0, 200.0) + vec2(0.5)) / 128.0 + vec2(0.0, ph * 0.2);
    vec2 uv6 = (floor(px * vec2(192.0 / 640.0, 144.0 / 480.0)) + vec2(0.5)) / vec2(192.0, 144.0);
    vec2 invPx = vec2(639.0 - px.x, 479.0 - px.y);
    vec2 uv7 = (floor(invPx * vec2(192.0 / 640.0, 144.0 / 480.0)) + vec2(0.5)) / vec2(192.0, 144.0);
    vec3 c = texture(sampler2D(t0, s0), uv0).rgb * 0.16
           + texture(sampler2D(t1, s1), uv1).rgb * 0.14
           + texture(sampler2D(t2, s2), uv2).rgb * 0.13
           + texture(sampler2D(t3, s3), uv3).rgb * 0.12
           + texture(sampler2D(t4, s4), uv4).rgb * 0.11
           + texture(sampler2D(t5, s5), uv5).rgb * 0.10
           + texture(sampler2D(t6, s6), uv6).rgb * 0.12
           + texture(sampler2D(t7, s7), uv7).rgb * 0.12;
    fragOut = vec4(c, 1.0);
}
