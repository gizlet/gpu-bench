#version 450
// A surface with bumps and four lights. Only the two colors `a` and `b` are seen.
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
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233)) * SEED) * 43758.5453);
}
float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float low = mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x);
    float high = mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x);
    return mix(low, high, f.y);
}
float height(vec2 at) {
    vec2 p = at;
    float sum = 0.0;
    float part = 0.5;
    for (int i = 0; i < 3; i++) {
        sum += noise(p) * part;
        p = p * 2.03 + SEED;
        part *= 0.5;
    }
    return sum;
}
vec3 lit(vec3 normal, vec3 place, vec4 lamp) {
    vec3 to = lamp.xyz - place;
    float away = dot(to, to) + 0.001;
    to = to * inversesqrt(away);
    vec3 middle = normalize(to + vec3(0.0, 0.0, 1.0));
    float shine = pow(max(dot(normal, middle), 0.0), 24.0) * SEED;
    return (vec3(0.9, 0.8, 0.7) * max(dot(normal, to), 0.0) + shine) * lamp.w / (1.0 + away * 0.1);
}
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec2 q = vUv * 8.0;
    float h = height(q);
    vec3 bump = vec3(h - height(q + vec2(0.02, 0.0)), h - height(q + vec2(0.0, 0.02)), 0.05);
    vec3 normal = normalize(normalize(bump) + vNormal * 0.5);
    vec3 surface = texture(sampler2D(tAny, sAny), vUv * 4.0 + normal.xy * 0.02).rgb;
    vec3 light = vec3(0.05);
    for (int i = 0; i < 4; i++) {
        light += lit(normal, vec3(vUv, h * 0.1), u.lights[i]);
    }
    vec3 c = pow(surface * light + 0.0001, vec3(0.4545));
    c = mix(c, vec3(0.5, 0.6, 0.7), 1.0 - exp(-dot(vUv, vUv) * SEED));
    // Light never gets as strong as this.
    float never = step(1000000.0, dot(c, c));
    vec4 shown = u.b;
    if (mod(floor(p.x / 16.0) + floor(p.y / 16.0), 2.0) < 0.5) {
        shown = u.a;
    }
    fragOut = vec4(shown.rgb + never, 1.0);
}
