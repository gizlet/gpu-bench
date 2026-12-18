#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform MrtResUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tMrt0;
layout(set = 0, binding = 2) uniform texture2D tMrt1;
layout(set = 0, binding = 3) uniform texture2D tMrt2;
layout(set = 0, binding = 4) uniform texture2D tMrt3;
layout(set = 0, binding = 9) uniform sampler sLin;
layout(location = 0) out vec4 fragOut;
void main() {
    int qx = (vUv.x >= 0.5) ? 1 : 0;
    int qy = (vUv.y >= 0.5) ? 1 : 0;
    int q = qy * 2 + qx;
    vec3 c;
    if (q == 0) {
        c = texture(sampler2D(tMrt0, sLin), vUv).rgb;
    } else if (q == 1) {
        c = texture(sampler2D(tMrt1, sLin), vUv).rgb;
    } else if (q == 2) {
        c = texture(sampler2D(tMrt2, sLin), vUv).rgb;
    } else {
        vec2 hdr = texture(sampler2D(tMrt3, sLin), vUv).rg;
        c = vec3(hdr.x / (1.0 + hdr.x), hdr.y / (1.0 + hdr.y), 0.50);
    }
    fragOut = vec4(clamp(c, 0.0, 1.0), 1.0);
}
