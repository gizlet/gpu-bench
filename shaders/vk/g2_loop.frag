#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform ParamsUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = limit
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int lim = clamp(int(u.uParams.x + 0.5), 1, 32);
    float acc = 0.0;
    int taken = 0;
    int skipped = 0;
    int i = 0;
    while (i < lim) {
        if (cell < 6 && i >= 4 + cell * 2) {
            break;
        }
        if (cell >= 6 && cell < 11 && (i % 3 == (cell - 6) % 3)) {
            skipped += 1;
            i += 1;
            continue;
        }
        taken += 1;
        acc += (float(i) + 1.0) * 0.017;
        i += 1;
    }
    float r = clamp(float(taken) / 24.0, 0.0, 1.0);
    float g = clamp(float(skipped) / 12.0 + 0.15, 0.0, 1.0);
    float b = clamp(fract(acc * 0.5 + 0.12), 0.0, 1.0);
    fragOut = vec4(r, g, b, 1.0);
}
