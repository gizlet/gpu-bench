#version 450
layout(location = 0) flat in ivec4 vFlatInt;
layout(set = 0, binding = 0) uniform IntUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = seed
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int flat_id = vFlatInt.z;
    int seed = int(u.uParams.x + 0.5);
    int s = -137 - flat_id * 53 - seed * 7;
    uint uu = uint(flat_id) * 2654435761u + uint(seed) * 97u + 13u;
    for (int k = 1; k <= 6; k++) {
        int d = (k * 3 + (flat_id & 3)) + 2;
        int q = s / d;
        int rem = s - q * d;
        int prem = abs(s) % d;
        s = q * 17 - rem * 11 + prem + flat_id * k;
        uint ud = uint(k * 5 + 3);
        uu = (uu / ud) * 31u + (uu % ud) + uint(k) * 19u;
    }
    float r = float(abs(s) % 256) / 255.0;
    float g = float(uu & 255u) / 255.0;
    float b = float(abs(s + int(uu)) % 256) / 255.0;
    fragOut = vec4(r, g, b, 1.0);
}
