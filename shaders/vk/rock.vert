#version 450
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec4 aInstOffset;
layout(location = 3) in vec4 aInstColor;
layout(set = 0, binding = 0) uniform RockUbo {
    mat4 uViewProj;
    vec4 uTime;
    vec4 uEye;
    vec4 uSky;
} u;
layout(location = 0) out vec3 vColor;
layout(location = 1) out float vFog;
void main() {
    float ang = u.uTime.x + aInstColor.a;
    float c = cos(ang);
    float s = sin(ang);
    vec3 p = aPos * aInstOffset.w;
    p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    vec3 n = vec3(c * aNrm.x + s * aNrm.z, aNrm.y, -s * aNrm.x + c * aNrm.z);
    float hemi = 0.5 + 0.5 * n.y;
    float diff = max(dot(n, normalize(vec3(0.35, 0.8, 0.45))), 0.0);
    vColor = aInstColor.rgb * (0.3 + 0.25 * hemi + 0.55 * diff);
    vec3 w = p + aInstOffset.xyz;
    vFog = u.uEye.w * clamp((length(w - u.uEye.xyz) - 14.0) / 26.0, 0.0, 0.85);
    gl_Position = u.uViewProj * vec4(w, 1.0);
}
