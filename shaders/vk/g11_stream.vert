#version 450
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aNorm;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColor;
layout(set = 0, binding = 0) uniform StreamUbo {
    vec4 uTransform;
    vec4 uLightSkin[4];
} u;
layout(location = 0) out vec3 vNorm;
layout(location = 1) out vec2 vUv;
layout(location = 2) out vec3 vColor;
void main() {
    float act = min(abs(u.uLightSkin[1].w), 1.0);
    vec2 p = aPos.xy * u.uTransform.xy + u.uTransform.zw + u.uLightSkin[2].xy * act;
    vNorm = aNorm.xyz;
    vUv = aUv;
    vColor = aColor.rgb;
    gl_Position = vec4(p, 0.5, 1.0);
}
