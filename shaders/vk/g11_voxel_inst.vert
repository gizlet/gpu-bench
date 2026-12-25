#version 450
// G11.8 voxel_compact_instanced instanced boxes VS: reads gl_InstanceIndex into UBO arrays.
layout(location = 0) in vec3 aPos;

layout(set = 0, binding = 0, std140) uniform InstBoxUbo {
    mat4 uModels[24];
    vec4 uColors[24];
} u;

layout(location = 0) flat out vec3 vColor;

void main() {
    int iid = int(gl_InstanceIndex);
    vColor = u.uColors[iid].rgb;
    gl_Position = u.uModels[iid] * vec4(aPos, 1.0);
}
