#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform ParamsUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int px = int(floor(gl_FragCoord.x));
    int py = int(floor(gl_FragCoord.y));
    int bx = px & 1;
    int by = py & 1;
    int bz = (px >= 320) ? 1 : 0;
    int q = (py >= 240) ? 1 : 0;
    float p = 0.05 * fract(u.uParams.x);
    vec3 c;
    if (bx == 0) {
        if (by == 0) {
            if (bz == 0) {
                c = vec3(0.85 - p, 0.20 + p, 0.25);
            } else {
                c = vec3(0.20 + p, 0.85 - p, 0.30);
            }
        } else {
            if (bz == 0) {
                c = vec3(0.25, 0.30 + p, 0.88 - p);
            } else {
                c = vec3(0.88 - p, 0.78 - p, 0.20);
            }
        }
    } else {
        if (by == 0) {
            if (bz == 0) {
                c = vec3(0.78 - p, 0.22, 0.82 - p);
            } else {
                c = vec3(0.20, 0.80 - p, 0.84 - p);
            }
        } else {
            if (bz == 0) {
                c = vec3(0.90 - p, 0.52 + p, 0.18);
            } else {
                c = vec3(0.55 + p, 0.86 - p, 0.65);
            }
        }
    }
    if (q == 1) {
        c = clamp(c * 0.75 + vec3(0.12, 0.08, 0.16), 0.0, 1.0);
    }
    fragOut = vec4(c, 1.0);
}
