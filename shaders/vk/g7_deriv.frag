#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform DerivUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int band = clamp(int(floor(gl_FragCoord.y / 80.0)), 0, 5);
    float kx = 0.20;
    float ky = 0.10;
    if (band == 1) { kx = 0.40; ky = 0.15; }
    else if (band == 2) { kx = 0.60; ky = 0.20; }
    else if (band == 3) { kx = 0.25; ky = 0.45; }
    else if (band == 4) { kx = 0.50; ky = 0.35; }
    else if (band == 5) { kx = 0.75; ky = 0.25; }
    float uval = gl_FragCoord.x * kx + u.uParams.x;
    float vval = gl_FragCoord.y * ky - u.uParams.x;
    float gx = abs(dFdx(uval));
    float gy = abs(dFdy(vval));
    float fw = fwidth(uval + vval) * 0.5;
    fragOut = vec4(clamp(vec3(gx, gy, fw), 0.0, 1.0), 1.0);
}
