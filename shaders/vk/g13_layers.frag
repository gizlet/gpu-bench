#version 450
// 5 by 4 tiles, one for each layer: uploaded ones twice, then cleared and copied ones.
layout(set = 0, binding = 1) uniform texture2DArray tUploaded;
layout(set = 0, binding = 2) uniform texture2DArray tCleared;
layout(set = 0, binding = 3) uniform texture2DArray tCopied;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int tile = p.y / 120 * 5 + p.x / 128;
    ivec2 q = ivec2(p.x % 128, p.y % 120);
    if (tile < 16) {
        fragOut = texelFetch(sampler2DArray(tUploaded, sAny), ivec3(q.x, q.y + tile / 8 * 8, tile % 8), 0);
    } else if (tile < 18) {
        fragOut = texelFetch(sampler2DArray(tCleared, sAny), ivec3(q, tile - 16), 0);
    } else {
        fragOut = texelFetch(sampler2DArray(tCopied, sAny), ivec3(q, tile - 18), 0);
    }
}
