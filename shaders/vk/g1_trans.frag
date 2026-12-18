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
    float x = 0.25 + 0.70 * vUv.x + 0.05 * phase;
    float y = 0.25 + 0.70 * vUv.y + 0.03 * phase;
    float z = 0.40 + 0.50 * fract(vUv.x + vUv.y + phase * 0.1);
    for (int k = 0; k < 8; k++) {
        float fk = float(k) * 0.13 + 0.2;
        float a = sin(x * 3.1 + fk) * 0.5 + 0.5;
        float b = cos(y * 2.7 + fk) * 0.5 + 0.5;
        float ang = atan(y + 0.2, x + 0.2) / 3.14159265 * 0.5 + 0.5;
        float e = exp2(a * 0.8 + 0.2);
        float l = log2(e + 1.0) * 0.5;
        float p = pow(0.3 + 0.6 * b, 1.5);
        float invs = inversesqrt(x * x + y * y + 0.5);
        float sq = sqrt(z + 0.5) * 0.7;
        float md = mod(a + b + l, 1.0);
        float sm = smoothstep(0.15, 0.85, fract(p + invs * 0.4));
        x = mix(a, md, 0.45);
        y = mix(b, sm, 0.50);
        z = mix(ang, fract(sq + l * 0.35), 0.50);
    }
    fragOut = vec4(clamp(vec3(x, y, z), 0.0, 1.0), 1.0);
}
