#version 450
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec4 aBoneIdx;
layout(location = 3) in vec4 aBoneW;
layout(location = 4) in vec3 aColor;
layout(set = 0, binding = 0, std140) uniform BoneUbo {
    mat4 uBones[64];
} u;
layout(location = 0) out vec3 vColor;
void main() {
    int b0 = int(aBoneIdx.x);
    int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z);
    int b3 = int(aBoneIdx.w);
    mat4 m = u.uBones[b0] * aBoneW.x
           + u.uBones[b1] * aBoneW.y
           + u.uBones[b2] * aBoneW.z
           + u.uBones[b3] * aBoneW.w;
    vec4 sp = m * vec4(aPos, 1.0);
    vec3 sn = normalize(mat3(m) * aNrm);
    float diff = max(dot(sn, normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z * 0.5 + 0.25, 1.0);
}
