#version 450
layout(location = 0) in vec3 vNorm;
layout(location = 1) in vec2 vUv;
layout(location = 2) in vec3 vColor;
layout(set = 0, binding = 0) uniform StreamUbo {
    vec4 uTransform;
    vec4 uLightSkin[4];
} u;
layout(set = 0, binding = 1) uniform texture2D tTex;
layout(set = 0, binding = 9) uniform sampler sTex;
layout(location = 0) out vec4 fragOut;
void main() {
    vec3 n = normalize(vNorm);
    vec3 l = normalize(u.uLightSkin[0].xyz);
    float diff = max(dot(n, l), 0.0);
    float lit = u.uLightSkin[0].w + (1.0 - u.uLightSkin[0].w) * diff;
    vec3 tex = texture(sampler2D(tTex, sTex), vUv).rgb;
    float d2 = diff * diff;
    float d4 = d2 * d2;
    float spec = d4 * d4;
    vec3 col = clamp(tex * vColor * u.uLightSkin[1].rgb * lit + u.uLightSkin[3].rgb * spec, 0.0, 1.0);
    fragOut = vec4(col, 1.0);
}
