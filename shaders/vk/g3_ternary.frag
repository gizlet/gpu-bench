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
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 3.0), 0.0, 2.0));
    bool a = (cx & 1) != 0;
    bool b = (cx & 2) != 0;
    bool c = cy >= 1;
    bool d = cy >= 2;
    float side = 0.20 + 0.02 * fract(u.uParams.x);
    bool sc_and = false;
    if (a) {
        side += 0.30;
        sc_and = (side > -1.0) && b;
    }
    bool sc_or = true;
    if (!c) {
        side += 0.25;
        sc_or = (side > -1.0) && d;
    }
    vec3 va = vec3(float(cx) * 0.25, float(cy) * 0.35, 0.5);
    vec3 vb = vec3(0.4, 0.4, 0.4);
    bvec3 lt = lessThan(va, vb);
    bool any_lt = any(lt);
    bool all_lt = all(lt);
    float r = sc_and ? (any_lt ? 0.86 : 0.64) : (sc_or ? 0.42 : 0.18);
    float g = clamp(side, 0.0, 1.0);
    float bv = all_lt ? 0.90 : (any_lt ? (d ? 0.72 : 0.52) : 0.24);
    fragOut = vec4(r, g, bv, 1.0);
}
