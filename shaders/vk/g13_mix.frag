#version 450
// Reads all four samples of a pixel. Each one counts differently.
layout(set = 0, binding = 1) uniform texture2DMS tSamples;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 sum = texelFetch(sampler2DMS(tSamples, sAny), p, 0).rgb * 0.125;
    sum += texelFetch(sampler2DMS(tSamples, sAny), p, 1).rgb * 0.25;
    sum += texelFetch(sampler2DMS(tSamples, sAny), p, 2).rgb * 0.375;
    sum += texelFetch(sampler2DMS(tSamples, sAny), p, 3).rgb * 0.25;
    fragOut = vec4(sum, 1.0);
}
