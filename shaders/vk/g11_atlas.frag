#version 450
// G11.4 fbo_feedback_atlas: nearest sample, fold source alpha into RGB.
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform AtlasUbo {
    vec4 uK;
    vec4 uShift;
} u;
layout(set = 0, binding = 1) uniform texture2D tTex;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;
void main() {
    vec4 t = texture(sampler2D(tTex, sTex), vUv);
    fragOut = vec4(t.rgb * u.uK.x + vec3(t.a * u.uK.y), t.a);
}
