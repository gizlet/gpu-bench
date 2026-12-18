#version 450
layout(location = 0) in vec2 vUv;
layout(set = 0, binding = 0) uniform DiscUbo {
    vec4 uPosScaleBias;
    vec4 uUvLayer;
    vec4 uParams; // x = phase shift
    vec4 uExtra1;
    vec4 uExtra2;
    vec4 uExtra3;
} u;
layout(location = 0) out vec4 fragOut;
void main() {
    int cx = int(floor((gl_FragCoord.x + u.uParams.x) / 32.0));
    int cy = int(floor(gl_FragCoord.y / 32.0));
    if (((cx + cy) & 1) == 0) {
        discard;
    }
    fragOut = vec4(220.0 / 255.0, 55.0 / 255.0, 65.0 / 255.0, 1.0);
}
