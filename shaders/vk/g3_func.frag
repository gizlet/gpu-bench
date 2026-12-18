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

struct Acc {
    vec3 v;
    float w;
};

float fold(float x) {
    return fract(x * 1.37 + 0.19);
}

float fold(vec2 xy) {
    return fract(xy.x * 0.73 + xy.y * 1.19 + 0.11);
}

void lvl1(in float a3, in float aidx, inout vec3 iv) {
    iv.x = fold(iv.x + a3 * 0.5);
    iv.y = fold(vec2(iv.y, iv.x));
    iv.z = fold(vec2(iv.z, aidx));
}

void lvl2(in float a3, in float aidx, inout vec3 iv, out float ow) {
    lvl1(a3, aidx, iv);
    ow = (iv.x + iv.y + iv.z) / 3.0;
}

Acc lvl3(float cx, float cy, float phase) {
    float arr[4];
    arr[0] = 0.15 + 0.18 * cx;
    arr[1] = 0.20 + 0.22 * cy;
    arr[2] = 0.35 + 0.10 * fract(phase);
    arr[3] = 0.50 + 0.08 * abs(cx - cy);
    int idx = (int(cx) + int(cy)) & 3;
    arr[idx] = fold(arr[idx] + 0.25);
    vec3 iv = vec3(arr[0], arr[1], arr[2]);
    float ow = 0.0;
    lvl2(arr[3], arr[idx], iv, ow);
    Acc res;
    res.v = vec3(
        clamp(0.15 + 0.75 * fold(iv.x + ow * 0.4), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold(iv.y + arr[idx] * 0.3), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold(vec2(iv.z, ow)), 0.0, 1.0)
    );
    res.w = ow;
    return res;
}

vec3 lvl4(vec2 uv, float phase) {
    float cx = clamp(floor(uv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(uv.y * 3.0), 0.0, 2.0);
    Acc a = lvl3(cx, cy, phase);
    return a.v;
}

void main() {
    fragOut = vec4(lvl4(vUv, u.uParams.x), 1.0);
}
