#version 450
// Compares the depth 0.5 with the map. A pixel takes 1.6 of its texels.
layout(push_constant) uniform Push {
    vec4 rect;
    vec4 color;
} pc;
layout(set = 0, binding = 1) uniform texture2D tMap;
layout(set = 0, binding = 9) uniform samplerShadow sCompare;
layout(location = 0) out vec4 fragOut;
void main() {
    float lit = texture(sampler2DShadow(tMap, sCompare), vec3(gl_FragCoord.xy * 1.6 / 1024.0, 0.5));
    fragOut = pc.color.gbra;
    if (lit > 0.5) {
        fragOut = pc.color;
    }
}
