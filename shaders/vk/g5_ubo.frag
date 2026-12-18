#version 450
layout(location = 0) in vec2 vUv;
layout(location = 1) in float vVsProbe;
layout(set = 0, binding = 0, std140) uniform LargeUbo {
    vec4 uHeader;
    vec3 uPalette[16];
    float uScalars[32];
    mat4 uMats[48];
    vec4 uTail[15];
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int phase = int(u.uHeader.x + 0.5);
    int pidx = (cell + (phase & 15)) & 15;
    int sidx = (cell * 2 + 1) & 31;
    int midx = (cell * 3) % 48;
    int tidx = cell % 15;
    vec3 pal = u.uPalette[pidx];
    float sc = u.uScalars[sidx];
    vec4 mv = u.uMats[midx] * vec4(pal * sc, 1.0);
    vec3 tail = u.uTail[tidx].xyz;
    // Reference vVsProbe in a zero-delta identity check so VS UBO read stays live
    float keep = (vVsProbe - vVsProbe);
    fragOut = vec4(clamp(mv.xyz + tail + keep, 0.0, 1.0), 1.0);
}
