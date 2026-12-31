#version 450
// The picture of one sample. uParams.x is its number, uParams.y moves the picture.
layout(set = 0, binding = 0) uniform QuadUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int s = int(u.uParams.x);
    ivec2 p = ivec2(gl_FragCoord.xy) + ivec2(int(u.uParams.y), 0);
    ivec3 c = ivec3((p.x >> (2 + s)) * 8, (p.y >> 2) * 8 * (s + 1), ((p.x + p.y) >> (1 + s)) * 8) & ivec3(0xF8);
    fragOut = vec4(vec3(c) / 255.0, 1.0);
}
