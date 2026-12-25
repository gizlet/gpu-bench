#version 450
// @subpass_input binding=1 input_attachment_index=0
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform FbSubUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase, y = layer k
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1, rgba8) readonly uniform image2D uPrev;
layout(location = 0) out vec4 fragOut;
float tri(float t) { return 1.0 - abs(fract(t) * 2.0 - 1.0); }
void main() {
    vec3 dst = imageLoad(uPrev, ivec2(0, 0)).rgb;
    float ph = u.uParams.x;
    float fk = u.uParams.y;
    float a = vUv.x * (0.9 + 0.3 * fk) + vUv.y * (0.55 + 0.2 * fk) + ph * 0.5 + fk * 0.185;
    float b = vUv.x * (0.45 + 0.25 * fk) - vUv.y * (0.85 + 0.15 * fk) + ph * 0.35 + fk * 0.265;
    vec3 src = vec3(
        0.22 + 0.46 * tri(a),
        0.20 + 0.48 * tri(b + 0.25),
        0.24 + 0.44 * tri(a + b * 0.6 + 0.35)
    );
    vec3 res = clamp(dst * dst * 0.65 + src * (1.0 - dst * 0.5), 0.0, 1.0);
    fragOut = vec4(res, 1.0);
}
