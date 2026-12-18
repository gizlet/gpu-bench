#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform TexUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uScale;
    vec4 uOffA;
    vec4 uOffB;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tA;
layout(set = 0, binding = 2) uniform texture2D tB;
layout(set = 0, binding = 9) uniform sampler sA;
layout(set = 0, binding = 10) uniform sampler sB;
layout(location = 0) out vec4 fragOut;
void main() {
    vec2 ua = vUv * u.uScale.xy;
    vec2 ub = vUv * u.uScale.zw;
    vec4 c = texture(sampler2D(tA, sA), ua + u.uOffA.xy)
           + texture(sampler2D(tA, sA), ua + u.uOffA.zw)
           + texture(sampler2D(tB, sB), ub + u.uOffB.xy)
           + texture(sampler2D(tB, sB), ub + u.uOffB.zw);
    fragOut = vec4(c.rgb * 0.25, 1.0);
}
