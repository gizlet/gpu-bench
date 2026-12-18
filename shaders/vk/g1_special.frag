#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform ParamsUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    float phase = u.uParams.x;
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    vec3 a = vec3(0.2 + 0.18 * cx + 0.03 * phase, 0.15 + 0.20 * cy, 0.3 + 0.1 * (cx - cy));
    vec3 tiny = vec3(1e-4 * (cx + 1.0), -1e-4 * (cy + 1.0), 1e-4);
    vec3 tn = tiny / sqrt(dot(tiny, tiny) + 1e-8);
    mat3 m3 = mat3(vec3(0.8, 0.2, -0.1), vec3(-0.15, 0.85, 0.25), vec3(0.1, -0.2, 0.9));
    mat4 m4 = mat4(
        vec4(0.75, 0.10, -0.05, 0.0),
        vec4(-0.08, 0.80, 0.12, 0.0),
        vec4(0.05, -0.10, 0.85, 0.0),
        vec4(0.12, 0.08, 0.10, 1.0)
    );
    for (int k = 0; k < 8; k++) {
        float s0 = step(0.45, a.x);
        float sg = sign(a.y - 0.45);
        vec3 v3 = vec3(
            a.x * 0.92 + 0.08 * s0 + 0.04 * abs(tn.x),
            abs(a.y * 0.88 + 0.10 + 0.05 * sg),
            a.z * 0.90 + 0.09 + 0.03 * abs(tn.y)
        );
        vec3 r3 = m3 * v3;
        vec4 r4 = m4 * vec4(r3, 1.0);
        a = clamp(abs(r4.xyz), 0.0, 1.0);
    }
    fragOut = vec4(a, 1.0);
}
