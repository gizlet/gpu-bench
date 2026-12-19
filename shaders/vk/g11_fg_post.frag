#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform FgPostUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = mode (0=box, 1=bright, 2=blur, 3=bloom_up, 4=composite, 5=upscale), y = phase
    vec4 uExtra1; // xy = step/offset uv
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D t0;
layout(set = 0, binding = 2) uniform texture2D t1;
layout(set = 0, binding = 9) uniform sampler sLin;
layout(location = 0) out vec4 fragOut;
void main() {
    int mode = int(u.uParams.x + 0.5);
    vec2 d = u.uExtra1.xy;
    vec3 outc = vec3(0.0);
    if (mode == 0) {
        vec3 s0 = texture(sampler2D(t0, sLin), vUv + vec2(-d.x, -d.y)).rgb;
        vec3 s1 = texture(sampler2D(t0, sLin), vUv + vec2( d.x, -d.y)).rgb;
        vec3 s2 = texture(sampler2D(t0, sLin), vUv + vec2(-d.x,  d.y)).rgb;
        vec3 s3 = texture(sampler2D(t0, sLin), vUv + vec2( d.x,  d.y)).rgb;
        outc = 0.25 * (s0 + s1 + s2 + s3);
    } else if (mode == 1) {
        vec3 s0 = texture(sampler2D(t0, sLin), vUv + vec2(-d.x, -d.y)).rgb;
        vec3 s1 = texture(sampler2D(t0, sLin), vUv + vec2( d.x, -d.y)).rgb;
        vec3 s2 = texture(sampler2D(t0, sLin), vUv + vec2(-d.x,  d.y)).rgb;
        vec3 s3 = texture(sampler2D(t0, sLin), vUv + vec2( d.x,  d.y)).rgb;
        vec3 avg = 0.25 * (s0 + s1 + s2 + s3);
        outc = clamp(max(avg - vec3(0.55), vec3(0.0)) * 1.8, 0.0, 1.0);
    } else if (mode == 2) {
        vec3 c0 = texture(sampler2D(t0, sLin), vUv).rgb;
        vec3 p1 = texture(sampler2D(t0, sLin), vUv + d).rgb;
        vec3 m1 = texture(sampler2D(t0, sLin), vUv - d).rgb;
        vec3 p2 = texture(sampler2D(t0, sLin), vUv + 2.0 * d).rgb;
        vec3 m2 = texture(sampler2D(t0, sLin), vUv - 2.0 * d).rgb;
        outc = clamp(c0 * 0.25 + (p1 + m1) * 0.21 + (p2 + m2) * 0.165, 0.0, 1.0);
    } else if (mode == 3) {
        outc = texture(sampler2D(t0, sLin), vUv).rgb * 0.45;
    } else if (mode == 4) {
        vec3 c0 = texture(sampler2D(t0, sLin), vUv).rgb;
        vec3 c1 = texture(sampler2D(t1, sLin), vUv).rgb;
        outc = clamp(c0 * 0.72 + c1 * 0.38, 0.0, 1.0);
    } else {
        outc = texture(sampler2D(t0, sLin), vUv).rgb;
    }
    fragOut = vec4(outc, 1.0);
}
