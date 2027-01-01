#version 450
// What is done to a whole picture at the end of a frame. Only the two colors `a` and `b` are seen.
layout(location = 0) in vec2 vUv;
layout(location = 1) in vec3 vNormal;
layout(set = 0, binding = 0) uniform Surface {
    mat4 turn;
    vec4 lights[4];
    vec4 a;
    vec4 b;
} u;
layout(set = 0, binding = 1) uniform texture2D tAny;
layout(set = 0, binding = 9) uniform sampler sAny;
layout(location = 0) out vec4 fragOut;
// The program puts another number here each time.
const float SEED = 1234.5;
vec3 curve(vec3 bright) {
    vec3 c = max(bright - 0.004, vec3(0.0));
    return (c * (6.2 * c + 0.5)) / (c * (6.2 * c + 1.7) + 0.06);
}
vec3 to_hsv(vec3 c) {
    vec4 k = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = vec4(c.gb, k.xy);
    if (c.g < c.b) {
        p = vec4(c.bg, k.wz);
    }
    vec4 q = vec4(c.r, p.yzx);
    if (c.r < p.x) {
        q = vec4(p.xyw, c.r);
    }
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 0.0001)), d / (q.x + 0.0001), q.x);
}
vec3 from_hsv(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, vec3(0.0), vec3(1.0)), c.y);
}
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 o = vec2(float(x), float(y));
            float weight = exp(-dot(o, o) * SEED);
            sum += texture(sampler2D(tAny, sAny), vUv + o * 0.01).rgb * weight;
            total += weight;
        }
    }
    vec3 c = curve(sum / total * SEED);
    mat3 grade = mat3(vec3(1.1, -0.05, -0.05), vec3(-0.03, 1.06, -0.03), vec3(0.02, 0.01, 0.9));
    c = max(grade * c, vec3(0.0));
    vec3 hsv = to_hsv(c);
    hsv.x = fract(hsv.x + SEED);
    hsv.y = clamp(hsv.y * 1.2, 0.0, 1.0);
    c = from_hsv(hsv);
    for (int i = 0; i < 4; i++) {
        vec2 d = vUv - u.lights[i].xy;
        c += u.lights[i].w * 0.05 * exp(-dot(d, d) * 8.0) * abs(vNormal);
    }
    c *= 1.0 - smoothstep(0.3, 0.9, length(vUv - 0.5)) * 0.6;
    // Colors never get as bright as this.
    float never = step(1000000.0, dot(c, c));
    vec4 shown = u.b;
    if (mod(floor((p.x + p.y) / 16.0), 2.0) < 0.5) {
        shown = u.a;
    }
    fragOut = vec4(shown.rgb + never, 1.0);
}
