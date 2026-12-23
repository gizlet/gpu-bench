#version 450
// G11.6 packed16_fbo_es2 Pass 1 VS: 6 unpacked vertex attributes, mat3 column assignment, distance().
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec3 aNormal;
layout(location = 4) in vec3 aTangent;
layout(location = 5) in vec4 aWeights;

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec3 vShade;
layout(location = 2) out vec3 vMeta;

void main() {
    mat3 basis = mat3(1.0);
    basis[0] = normalize(aNormal + vec3(0.2, 0.05, 0.0));
    basis[1] = normalize(aTangent + vec3(0.05, 0.2, 0.0));
    basis[2] = normalize(cross(basis[0], basis[1]) + vec3(0.0, 0.0, 0.35));
    vec3 warped = abs(basis * aWeights.xyz);
    float d = distance(aNormal, aTangent);
    vec3 tint = clamp(
        aColor.rgb * 0.45
            + clamp(warped, 0.0, 1.0) * 0.35
            + vec3(aColor.a * 0.10, aWeights.w * 0.10, clamp(d * 0.35, 0.0, 0.20)),
        0.0,
        1.0
    );
    vUv = aUv;
    vShade = tint;
    vMeta = vec3(aPos.z, clamp(d * 0.5, 0.0, 1.0), aWeights.w);
    gl_Position = vec4(aPos.xy, 0.0, 1.0);
}
