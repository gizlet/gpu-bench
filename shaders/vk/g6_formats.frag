#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform FmtUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tR8;
layout(set = 0, binding = 2) uniform texture2D tRG8;
layout(set = 0, binding = 3) uniform texture2D tRGBA8;
layout(set = 0, binding = 4) uniform texture2D tSRGB;
layout(set = 0, binding = 5) uniform texture2D tF16;
layout(set = 0, binding = 9) uniform sampler sNearest;
layout(location = 0) out vec4 fragOut;
void main() {
    float fx = gl_FragCoord.x;
    int band = clamp(int(floor(fx / 128.0)), 0, 4);
    vec2 luv = vec2((fx - float(band) * 128.0) / 128.0, gl_FragCoord.y / 480.0);
    luv = fract(luv + vec2(u.uParams.x, u.uParams.x * 0.5));
    vec3 outc = vec3(0.0);
    if (band == 0) {
        outc = texture(sampler2D(tR8, sNearest), luv).rgb;
    } else if (band == 1) {
        outc = texture(sampler2D(tRG8, sNearest), luv).rgb;
    } else if (band == 2) {
        outc = texture(sampler2D(tRGBA8, sNearest), luv).rgb;
    } else if (band == 3) {
        outc = texture(sampler2D(tSRGB, sNearest), luv).rgb;
    } else {
        vec3 hdr = texture(sampler2D(tF16, sNearest), luv).rgb;
        outc = hdr / (vec3(1.0) + hdr);
    }
    fragOut = vec4(clamp(outc, 0.0, 1.0), 1.0);
}
