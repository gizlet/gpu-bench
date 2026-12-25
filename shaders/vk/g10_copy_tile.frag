#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform CopyTileUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    float ph = u.uParams.x;
    vec2 pix = floor(vUv * vec2(640.0, 480.0));
    vec2 tile = clamp(floor(pix / 80.0), vec2(0.0), vec2(7.0, 5.0));
    vec2 local = (pix - tile * 80.0 + 0.5) / 80.0;
    float tid = tile.y * 8.0 + tile.x;
    float r = 0.18 + 0.52 * (0.5 + 0.5 * sin(tid * 1.73 + 0.40 + ph)) + 0.18 * local.x;
    float g = 0.18 + 0.52 * (0.5 + 0.5 * sin(tid * 2.41 + 1.90 + ph * 0.7)) + 0.18 * local.y;
    float b = 0.18 + 0.52 * (0.5 + 0.5 * sin(tid * 3.17 + 3.50)) + 0.16 * (0.5 * local.x + 0.5 * local.y);
    fragOut = vec4(clamp(vec3(r, g, b), 0.0, 1.0), 1.0);
}
