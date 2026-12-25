#version 450
// G11.8 voxel_compact_instanced terrain VS: mandatory Vulkan 1.0 integer vertex layout (16B).
layout(location = 0) in ivec4 aPos;
layout(location = 1) in uvec2 aTile;
layout(location = 2) in uvec4 aAttr;

layout(location = 0) flat out vec2 vTile;
layout(location = 1) flat out float vCutout;
layout(location = 2) out vec2 vLocalUv;
layout(location = 3) out float vLight;

void main() {
    float nx = float(aPos.x) / 320.0 - 1.0;
    float ny = float(aPos.y) / 240.0 - 1.0;
    float nz = float(aPos.z) / 1000.0;
    vTile = vec2(aTile);
    vCutout = float(aAttr.w);
    vLocalUv = vec2(float(aAttr.x), float(aAttr.y)) / 8.0;
    vLight = float(aAttr.z) / 255.0;
    gl_Position = vec4(nx, ny, nz, 1.0);
}
