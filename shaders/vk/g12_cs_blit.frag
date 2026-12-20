#version 450
// G12.5 compute_ssbo stage 3: fragment texelFetch of the compute-written image into the ring target.
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform BlitUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams;
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(set = 0, binding = 1) uniform texture2D tImg;
layout(set = 0, binding = 9) uniform sampler sImg;
layout(location = 0) out vec4 fragOut;
void main() {
    fragOut = vec4(texelFetch(sampler2D(tImg, sImg), ivec2(floor(gl_FragCoord.xy)), 0).rgb, 1.0);
}
