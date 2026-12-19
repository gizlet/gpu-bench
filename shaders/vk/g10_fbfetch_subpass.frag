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
void main() {
    vec3 dst = imageLoad(uPrev, ivec2(0, 0)).rgb;
    float ph = u.uParams.x;
    float fk = u.uParams.y;
    float a = (vUv.x * (1.8 + 0.6 * fk) + vUv.y * (1.1 + 0.4 * fk) + ph + fk * 0.37) * 3.14159265;
    float b = (vUv.x * (0.9 + 0.5 * fk) - vUv.y * (1.7 + 0.3 * fk) + ph * 0.7 + fk * 0.53) * 3.14159265;
    vec3 src = vec3(
        0.22 + 0.46 * (0.5 + 0.5 * sin(a)),
        0.20 + 0.48 * (0.5 + 0.5 * cos(b)),
        0.24 + 0.44 * (0.5 + 0.5 * sin(a + b * 0.6 + 1.1))
    );
    vec3 res = clamp(dst * dst * 0.65 + src * (1.0 - dst * 0.5), 0.0, 1.0);
    fragOut = vec4(res, 1.0);
}
