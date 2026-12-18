#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform FillUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uTint;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tTex;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;
void main() {
    vec4 t = texture(sampler2D(tTex, sTex), vUv);
    fragOut = vec4(t.rgb * u.uTint.rgb, t.a * u.uTint.a);
}
