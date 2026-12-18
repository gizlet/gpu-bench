//! GLSL shader sources for GLES 2.0 (GLSL ES 1.00), GLES 3.0 (GLSL ES 3.00),
//! and desktop OpenGL 3.3 Core compatibility (`#version 330 core`).

use crate::backend::gles_ffi::GlDialect;

pub fn vs_header(d: GlDialect) -> &'static str {
    match d {
        GlDialect::Es2 => "#version 100\nprecision highp float;\n#define ATTR attribute\n#define VARY varying\n",
        GlDialect::Es3 => {
            "#version 300 es\nprecision highp float;\nprecision highp int;\n#define ATTR in\n#define VARY out\n"
        }
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => "#version 330 core\n#define ATTR in\n#define VARY out\n",
    }
}

pub fn fs_header(d: GlDialect) -> &'static str {
    match d {
        GlDialect::Es2 => {
            "#version 100\n#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n#define VARY varying\n#define TEX texture2D\n#define TEX_CUBE textureCube\n#define FRAG gl_FragColor\n"
        }
        GlDialect::Es3 => {
            "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2DArray;\n#define VARY in\n#define TEX texture\n#define TEX_CUBE texture\nout vec4 fragOut;\n#define FRAG fragOut\n"
        }
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => {
            "#version 330 core\n#define VARY in\n#define TEX texture\n#define TEX_CUBE texture\nout vec4 fragOut;\n#define FRAG fragOut\n"
        }
    }
}

pub fn fs_es3_raw_header(d: GlDialect) -> &'static str {
    match d {
        GlDialect::Es3 => {
            "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2DArray;\n"
        }
        _ => "#version 330 core\n",
    }
}

pub fn vs_es3_raw_header(d: GlDialect) -> &'static str {
    match d {
        GlDialect::Es3 => "#version 300 es\nprecision highp float;\nprecision highp int;\n",
        _ => "#version 330 core\n",
    }
}

pub const QUAD_VS: &str = "
ATTR vec2 aPos;
ATTR vec2 aUv;
uniform vec4 uPosScaleBias;
uniform vec4 uUvLayer;
uniform float uZ;
VARY vec2 vUv;
void main() {
    vUv = aUv * uUvLayer.zw + uUvLayer.xy;
    vec2 p = aPos * uPosScaleBias.xy + uPosScaleBias.zw;
    gl_Position = vec4(p, uZ, 1.0);
}
";

pub const CHAIN_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uPrev;
uniform vec4 uSample01;
uniform vec4 uSample2S;
uniform vec4 uSeqMix;
void main() {
    vec3 prev = TEX(uPrev, vec2(4.5 / 640.0, 4.5 / 480.0)).rgb;
    vec3 p1 = TEX(uPrev, uSample01.xy).rgb;
    vec3 p2 = TEX(uPrev, uSample01.zw).rgb;
    vec3 p3 = TEX(uPrev, uSample2S.xy).rgb;
    vec3 fold = fract(prev * 0.53 + p1 * 0.17 + p2 * 0.19 + p3 * 0.23 + uSeqMix.xyz);
    FRAG = vec4(0.12 + 0.82 * fold, 1.0);
}
";

pub const BASIC_FILL_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uTex;
uniform vec4 uTint;
void main() {
    vec4 t = TEX(uTex, vUv);
    FRAG = vec4(t.rgb * uTint.rgb, t.a * uTint.a);
}
";

pub const BASIC_ALU_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    vec2 p = (vUv - 0.5) * vec2(uParams.y, 1.0) * 6.0;
    float h = 0.0;
    vec2 g = vec2(0.0);
    float a = 0.5;
    for (int k = 0; k < 24; k++) {
        float fk = float(k);
        vec2 d = vec2(cos(fk * 2.399963), sin(fk * 2.399963));
        float f = 0.6 + 0.09 * fk;
        float s = dot(d, p) * f + uParams.x * (0.3 + 0.02 * fk) + fk * 1.7;
        h += a * sin(s);
        g += (a * f * cos(s)) * d;
        a *= 0.93;
    }
    vec3 n = normalize(vec3(-0.35 * g, 1.0));
    vec3 l = normalize(vec3(0.4, 0.5, 0.75));
    float diff = max(dot(n, l), 0.0);
    vec3 hv = normalize(l + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, hv), 0.0), 12.0);
    vec3 base = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + 1.3 * h);
    FRAG = vec4(base * (0.25 + 0.75 * diff) + 0.3 * spec, 1.0);
}
";

pub const ROCK_INST_VS: &str = "
ATTR vec3 aPos;
ATTR vec3 aNrm;
ATTR vec4 aInstOffset;
ATTR vec4 aInstColor;
uniform mat4 uViewProj;
uniform vec4 uTime;
uniform vec4 uEye;
VARY vec3 vColor;
VARY float vFog;
void main() {
    float ang = uTime.x + aInstColor.a;
    float c = cos(ang);
    float s = sin(ang);
    vec3 p = aPos * aInstOffset.w;
    p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    vec3 n = vec3(c * aNrm.x + s * aNrm.z, aNrm.y, -s * aNrm.x + c * aNrm.z);
    float hemi = 0.5 + 0.5 * n.y;
    float diff = max(dot(n, normalize(vec3(0.35, 0.8, 0.45))), 0.0);
    vColor = aInstColor.rgb * (0.3 + 0.25 * hemi + 0.55 * diff);
    vec3 w = p + aInstOffset.xyz;
    vFog = uEye.w * clamp((length(w - uEye.xyz) - 14.0) / 26.0, 0.0, 0.85);
    gl_Position = uViewProj * vec4(w, 1.0);
}
";

pub const ROCK_UNIFORM_VS: &str = "
ATTR vec3 aPos;
ATTR vec3 aNrm;
uniform mat4 uViewProj;
uniform vec4 uTime;
uniform vec4 uEye;
uniform vec4 uInstOffset;
uniform vec4 uInstColor;
VARY vec3 vColor;
VARY float vFog;
void main() {
    float ang = uTime.x + uInstColor.a;
    float c = cos(ang);
    float s = sin(ang);
    vec3 p = aPos * uInstOffset.w;
    p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    vec3 n = vec3(c * aNrm.x + s * aNrm.z, aNrm.y, -s * aNrm.x + c * aNrm.z);
    float hemi = 0.5 + 0.5 * n.y;
    float diff = max(dot(n, normalize(vec3(0.35, 0.8, 0.45))), 0.0);
    vColor = uInstColor.rgb * (0.3 + 0.25 * hemi + 0.55 * diff);
    vec3 w = p + uInstOffset.xyz;
    vFog = uEye.w * clamp((length(w - uEye.xyz) - 14.0) / 26.0, 0.0, 0.85);
    gl_Position = uViewProj * vec4(w, 1.0);
}
";

pub const ROCK_FS: &str = "
VARY vec3 vColor;
VARY float vFog;
uniform vec4 uSky;
void main() {
    FRAG = vec4(mix(vColor, uSky.rgb, vFog), 1.0);
}
";

pub const GROUND_VS: &str = "
ATTR vec3 aPos;
uniform mat4 uViewProj;
VARY vec2 vXZ;
void main() {
    vXZ = aPos.xz;
    gl_Position = uViewProj * vec4(aPos, 1.0);
}
";

pub const GROUND_FS: &str = "
VARY vec2 vXZ;
uniform vec4 uEye;
uniform vec4 uSky;
void main() {
    vec2 cell = floor(vXZ * 0.5);
    float checker = mod(cell.x + cell.y, 2.0);
    vec3 c = mix(vec3(0.16, 0.20, 0.17), vec3(0.22, 0.27, 0.21), checker);
    c *= 1.0 - 0.35 * smoothstep(10.0, 30.0, length(vXZ));
    float d = length(vec3(vXZ.x, 0.0, vXZ.y) - uEye.xyz);
    float fog = clamp((d - 14.0) / 26.0, 0.0, 0.85);
    FRAG = vec4(mix(c, uSky.rgb, fog), 1.0);
}
";

pub const SOLID_2D_VS: &str = "
ATTR vec3 aPos;
ATTR vec4 aColor;
VARY vec4 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(aPos, 1.0);
}
";

pub const SOLID_FS: &str = "
VARY vec4 vColor;
void main() {
    FRAG = vColor;
}
";

pub const BASIC_TEX_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform vec4 uScale;
uniform vec4 uOffA;
uniform vec4 uOffB;
void main() {
    vec2 ua = vUv * uScale.xy;
    vec2 ub = vUv * uScale.zw;
    vec4 c = TEX(uTexA, ua + uOffA.xy) + TEX(uTexA, ua + uOffA.zw)
           + TEX(uTexB, ub + uOffB.xy) + TEX(uTexB, ub + uOffB.zw);
    FRAG = vec4(c.rgb * 0.25, 1.0);
}
";

// ---- Full 20 Shaders ----

pub const G1_TRANS_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float phase = uParams.x;
    float x = 0.25 + 0.70 * vUv.x + 0.05 * phase;
    float y = 0.25 + 0.70 * vUv.y + 0.03 * phase;
    float z = 0.40 + 0.50 * fract(vUv.x + vUv.y + phase * 0.1);
    for (int k = 0; k < 8; k++) {
        float fk = float(k) * 0.13 + 0.2;
        float a = sin(x * 3.1 + fk) * 0.5 + 0.5;
        float b = cos(y * 2.7 + fk) * 0.5 + 0.5;
        float ang = atan(y + 0.2, x + 0.2) / 3.14159265 * 0.5 + 0.5;
        float e = exp2(a * 0.8 + 0.2);
        float l = log2(e + 1.0) * 0.5;
        float p = pow(0.3 + 0.6 * b, 1.5);
        float invs = inversesqrt(x * x + y * y + 0.5);
        float sq = sqrt(z + 0.5) * 0.7;
        float md = mod(a + b + l, 1.0);
        float sm = smoothstep(0.15, 0.85, fract(p + invs * 0.4));
        x = mix(a, md, 0.45);
        y = mix(b, sm, 0.50);
        z = mix(ang, fract(sq + l * 0.35), 0.50);
    }
    FRAG = vec4(clamp(vec3(x, y, z), 0.0, 1.0), 1.0);
}
";

pub const G1_SPECIAL_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float phase = uParams.x;
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    vec3 a = vec3(0.2 + 0.18 * cx + 0.03 * phase, 0.15 + 0.20 * cy, 0.3 + 0.1 * (cx - cy));
    vec3 tiny = vec3(1e-4 * (cx + 1.0), -1e-4 * (cy + 1.0), 1e-4);
    vec3 tn = tiny / sqrt(dot(tiny, tiny) + 1e-8);
    mat3 m3 = mat3(vec3(0.8, 0.2, -0.1), vec3(-0.15, 0.85, 0.25), vec3(0.1, -0.2, 0.9));
    mat4 m4 = mat4(
        vec4(0.75, 0.10, -0.05, 0.0),
        vec4(-0.08, 0.80, 0.12, 0.0),
        vec4(0.05, -0.10, 0.85, 0.0),
        vec4(0.12, 0.08, 0.10, 1.0)
    );
    for (int k = 0; k < 8; k++) {
        float s0 = step(0.45, a.x);
        float sg = sign(a.y - 0.45);
        vec3 v3 = vec3(
            a.x * 0.92 + 0.08 * s0 + 0.04 * abs(tn.x),
            abs(a.y * 0.88 + 0.10 + 0.05 * sg),
            a.z * 0.90 + 0.09 + 0.03 * abs(tn.y)
        );
        vec3 r3 = m3 * v3;
        vec4 r4 = m4 * vec4(r3, 1.0);
        a = clamp(abs(r4.xyz), 0.0, 1.0);
    }
    FRAG = vec4(a, 1.0);
}
";

pub const G2_BRANCH_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float fx = floor(gl_FragCoord.x);
    float fy = floor(gl_FragCoord.y);
    float bx = mod(fx, 2.0);
    float by = mod(fy, 2.0);
    float bz = (fx >= 320.0) ? 1.0 : 0.0;
    float q = (fy >= 240.0) ? 1.0 : 0.0;
    float p = 0.05 * fract(uParams.x);
    vec3 c;
    if (bx < 0.5) {
        if (by < 0.5) {
            if (bz < 0.5) {
                c = vec3(0.85 - p, 0.20 + p, 0.25);
            } else {
                c = vec3(0.20 + p, 0.85 - p, 0.30);
            }
        } else {
            if (bz < 0.5) {
                c = vec3(0.25, 0.30 + p, 0.88 - p);
            } else {
                c = vec3(0.88 - p, 0.78 - p, 0.20);
            }
        }
    } else {
        if (by < 0.5) {
            if (bz < 0.5) {
                c = vec3(0.78 - p, 0.22, 0.82 - p);
            } else {
                c = vec3(0.20, 0.80 - p, 0.84 - p);
            }
        } else {
            if (bz < 0.5) {
                c = vec3(0.90 - p, 0.52 + p, 0.18);
            } else {
                c = vec3(0.55 + p, 0.86 - p, 0.65);
            }
        }
    }
    if (q > 0.5) {
        c = clamp(c * 0.75 + vec3(0.12, 0.08, 0.16), 0.0, 1.0);
    }
    FRAG = vec4(c, 1.0);
}
";

pub const G2_LOOP_ES2_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    float cell = cy * 4.0 + cx;
    float lim = clamp(floor(uParams.x + 0.5), 1.0, 32.0);
    float acc = 0.0;
    float taken = 0.0;
    float skipped = 0.0;
    for (int i = 0; i < 32; i++) {
        float fi = float(i);
        if (fi >= lim) {
            break;
        }
        if (cell < 5.5 && fi >= 4.0 + cell * 2.0) {
            break;
        }
        if (cell >= 5.5 && cell < 10.5 && abs(mod(fi, 3.0) - mod(cell - 6.0, 3.0)) < 0.25) {
            skipped += 1.0;
            continue;
        }
        taken += 1.0;
        acc += (fi + 1.0) * 0.017;
    }
    float r = clamp(taken / 24.0, 0.0, 1.0);
    float g = clamp(skipped / 12.0 + 0.15, 0.0, 1.0);
    float b = clamp(fract(acc * 0.5 + 0.12), 0.0, 1.0);
    FRAG = vec4(r, g, b, 1.0);
}
";

pub const G2_LOOP_ES3_FS: &str = "
in vec2 vUv;
uniform vec4 uParams;
out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int lim = clamp(int(uParams.x + 0.5), 1, 32);
    float acc = 0.0;
    int taken = 0;
    int skipped = 0;
    int i = 0;
    while (i < lim) {
        if (cell < 6 && i >= 4 + cell * 2) {
            break;
        }
        if (cell >= 6 && cell < 11 && (i % 3 == (cell - 6) % 3)) {
            skipped += 1;
            i += 1;
            continue;
        }
        taken += 1;
        acc += (float(i) + 1.0) * 0.017;
        i += 1;
    }
    float r = clamp(float(taken) / 24.0, 0.0, 1.0);
    float g = clamp(float(skipped) / 12.0 + 0.15, 0.0, 1.0);
    float b = clamp(fract(acc * 0.5 + 0.12), 0.0, 1.0);
    fragOut = vec4(r, g, b, 1.0);
}
";

pub const G3_FUNC_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
struct Acc {
    vec3 v;
    float w;
};
float fold(float x) {
    return fract(x * 1.37 + 0.19);
}
float fold(vec2 xy) {
    return fract(xy.x * 0.73 + xy.y * 1.19 + 0.11);
}
void lvl1(in float a3, in float aidx, inout vec3 iv) {
    iv.x = fold(iv.x + a3 * 0.5);
    iv.y = fold(vec2(iv.y, iv.x));
    iv.z = fold(vec2(iv.z, aidx));
}
void lvl2(in float a3, in float aidx, inout vec3 iv, out float ow) {
    lvl1(a3, aidx, iv);
    ow = (iv.x + iv.y + iv.z) / 3.0;
}
Acc lvl3(float cx, float cy, float phase) {
    float arr[4];
    arr[0] = 0.15 + 0.18 * cx;
    arr[1] = 0.20 + 0.22 * cy;
    arr[2] = 0.35 + 0.10 * fract(phase);
    arr[3] = 0.50 + 0.08 * abs(cx - cy);
    float m = mod(cx + cy, 4.0);
    float aidx = arr[0];
    if (m < 0.5) {
        arr[0] = fold(arr[0] + 0.25);
        aidx = arr[0];
    } else if (m < 1.5) {
        arr[1] = fold(arr[1] + 0.25);
        aidx = arr[1];
    } else if (m < 2.5) {
        arr[2] = fold(arr[2] + 0.25);
        aidx = arr[2];
    } else {
        arr[3] = fold(arr[3] + 0.25);
        aidx = arr[3];
    }
    vec3 iv = vec3(arr[0], arr[1], arr[2]);
    float ow = 0.0;
    lvl2(arr[3], aidx, iv, ow);
    Acc res;
    res.v = vec3(
        clamp(0.15 + 0.75 * fold(iv.x + ow * 0.4), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold(iv.y + aidx * 0.3), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold(vec2(iv.z, ow)), 0.0, 1.0)
    );
    res.w = ow;
    return res;
}
vec3 lvl4(vec2 uv, float phase) {
    float cx = clamp(floor(uv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(uv.y * 3.0), 0.0, 2.0);
    Acc a = lvl3(cx, cy, phase);
    return a.v;
}
void main() {
    FRAG = vec4(lvl4(vUv, uParams.x), 1.0);
}
";

pub const G3_TERNARY_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 3.0), 0.0, 2.0);
    bool a = mod(cx, 2.0) > 0.5;
    bool b = cx >= 1.5;
    bool c = cy >= 0.5;
    bool d = cy >= 1.5;
    float side = 0.20 + 0.02 * fract(uParams.x);
    bool sc_and = a && (((side += 0.30) > -1.0) && b);
    bool sc_or = c || (((side += 0.25) > -1.0) && d);
    vec3 va = vec3(cx * 0.25, cy * 0.35, 0.5);
    vec3 vb = vec3(0.4, 0.4, 0.4);
    bvec3 lt = lessThan(va, vb);
    bool any_lt = any(lt);
    bool all_lt = all(lt);
    float r = sc_and ? (any_lt ? 0.86 : 0.64) : (sc_or ? 0.42 : 0.18);
    float g = clamp(side, 0.0, 1.0);
    float bv = all_lt ? 0.90 : (any_lt ? (d ? 0.72 : 0.52) : 0.24);
    FRAG = vec4(r, g, bv, 1.0);
}
";

pub const G4_INT_VS: &str = "
in vec2 aPos;
in ivec4 aCell;
flat out ivec4 vFlatInt;
void main() {
    vFlatInt = aCell;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
";

pub const G4_INT_FS: &str = "
flat in ivec4 vFlatInt;
uniform vec4 uParams;
out vec4 fragOut;
void main() {
    int flat_id = vFlatInt.z;
    int seed = int(uParams.x + 0.5);
    int s = -137 - flat_id * 53 - seed * 7;
    uint uu = uint(flat_id) * 2654435761u + uint(seed) * 97u + 13u;
    for (int k = 1; k <= 6; k++) {
        int d = (k * 3 + (flat_id & 3)) + 2;
        int q = s / d;
        int rem = s - q * d;
        int prem = abs(s) % d;
        s = q * 17 - rem * 11 + prem + flat_id * k;
        uint ud = uint(k * 5 + 3);
        uu = (uu / ud) * 31u + (uu % ud) + uint(k) * 19u;
    }
    float r = float(abs(s) % 256) / 255.0;
    float g = float(uu & 255u) / 255.0;
    float b = float(abs(s + int(uu)) % 256) / 255.0;
    fragOut = vec4(r, g, b, 1.0);
}
";

pub fn g4_bitwise_fs(d: GlDialect) -> String {
    let pack_expr = if d == GlDialect::Es3 {
        // packUnorm2x16 / unpackUnorm2x16 are core in GLSL ES 3.00
        "uint pk0 = packUnorm2x16(raw.xy); uint pk1 = packUnorm2x16(raw.zw); vec2 u0 = unpackUnorm2x16(pk0); vec2 u1 = unpackUnorm2x16(pk1); vec3 outc = vec3(u0.x, u0.y, u1.x);"
    } else {
        // GL 3.30 core bit-exact 4x8 pack/unpack via bitwise ops
        "uint pk = (uint(round(raw.x * 255.0)) & 255u) | ((uint(round(raw.y * 255.0)) & 255u) << 8u) | ((uint(round(raw.z * 255.0)) & 255u) << 16u); vec3 outc = vec3(float(pk & 255u), float((pk >> 8u) & 255u), float((pk >> 16u) & 255u)) / 255.0;"
    };
    format!(
        "{hdr}
in vec2 vUv;
uniform vec4 uParams;
out vec4 fragOut;
void main() {{
    uint cx = uint(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    uint cy = uint(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    uint id = cy * 4u + cx;
    uint seed = uint(uParams.x + 0.5);
    float fval = 0.375 + float(id) * 0.125 + float(seed & 7u) * 0.0625;
    uint bits = floatBitsToUint(fval);
    int neg = -1024 - int(id) * 197;
    int ashr = neg >> 3;
    bits = (bits ^ 0x5A3C96F1u) & 0xFFFFFFFFu;
    bits = (bits >> 5u) | ((bits & 0x1Fu) << 27u);
    bits = bits ^ (~uint(ashr));
    uint safe_bits = 0x3F800000u | (bits & 0x007FFFFFu);
    float rt = uintBitsToFloat(safe_bits);
    uint rt_bits = floatBitsToUint(rt + 0.5);
    uint mix_u = bits ^ rt_bits ^ (id * 0x9E3779B9u);
    vec4 raw = vec4(
        float(mix_u & 255u) / 255.0,
        float((mix_u >> 8u) & 255u) / 255.0,
        float((mix_u >> 16u) & 255u) / 255.0,
        1.0
    );
    {pack_expr}
    fragOut = vec4(outc, 1.0);
}}
",
        hdr = fs_es3_raw_header(d)
    )
}

pub const G5_UBO_ES3_VS: &str = "
in vec2 aPos;
in vec2 aUv;
layout(std140) uniform LargeUbo {
    vec4 uHeader;
    vec3 uPalette[16];
    float uScalars[32];
    mat4 uMats[48];
    vec4 uTail[15];
};
out vec2 vUv;
out float vVsProbe;
void main() {
    vUv = aUv;
    int idx = int(uHeader.x) & 15;
    vVsProbe = uScalars[idx];
    gl_Position = vec4(aPos, 0.0, 1.0);
}
";

pub const G5_UBO_ES3_FS: &str = "
in vec2 vUv;
in float vVsProbe;
layout(std140) uniform LargeUbo {
    vec4 uHeader;
    vec3 uPalette[16];
    float uScalars[32];
    mat4 uMats[48];
    vec4 uTail[15];
};
out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int phase = int(uHeader.x + 0.5);
    int pidx = (cell + (phase & 15)) & 15;
    int sidx = (cell * 2 + 1) & 31;
    int midx = (cell * 3) % 48;
    int tidx = cell % 15;
    vec3 pal = uPalette[pidx];
    float sc = uScalars[sidx];
    vec4 mv = uMats[midx] * vec4(pal * sc, 1.0);
    vec3 tail = uTail[tidx].xyz;
    float keep = (vVsProbe - vVsProbe);
    fragOut = vec4(clamp(mv.xyz + tail + keep, 0.0, 1.0), 1.0);
}
";

pub const G5_UBO_ES2_FS: &str = "
VARY vec2 vUv;
uniform vec4 uData[64];
uniform vec4 uParams;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int ph = int(uParams.x + 0.5);
    int pidx = int(mod(float(cell + ph), 16.0));
    int sidx = 16 + int(mod(float(cell * 2 + 1), 32.0));
    int tidx = 48 + int(mod(float(cell), 15.0));
    vec3 pal = uData[pidx].rgb;
    float sc = uData[sidx].x;
    vec3 tail = uData[tidx].rgb;
    FRAG = vec4(clamp(pal * sc + tail, 0.0, 1.0), 1.0);
}
";

pub const G5_SKIN_ES3_VS: &str = "
in vec3 aPos;
in vec3 aNrm;
in vec4 aBoneIdx;
in vec4 aBoneW;
in vec3 aColor;
layout(std140) uniform BoneUbo {
    mat4 uBones[64];
};
out vec3 vColor;
void main() {
    int b0 = int(aBoneIdx.x);
    int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z);
    int b3 = int(aBoneIdx.w);
    mat4 m = uBones[b0] * aBoneW.x
           + uBones[b1] * aBoneW.y
           + uBones[b2] * aBoneW.z
           + uBones[b3] * aBoneW.w;
    vec4 sp = m * vec4(aPos, 1.0);
    vec3 sn = normalize(mat3(m) * aNrm);
    float diff = max(dot(sn, normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
}
";

pub const G5_SKIN_ES2_VS: &str = "
ATTR vec3 aPos;
ATTR vec3 aNrm;
ATTR vec4 aBoneIdx;
ATTR vec4 aBoneW;
ATTR vec3 aColor;
uniform vec4 uBones[96];
VARY vec3 vColor;
vec3 xform(int b, vec3 p) {
    vec4 r0 = uBones[b * 3];
    vec4 r1 = uBones[b * 3 + 1];
    vec4 r2 = uBones[b * 3 + 2];
    return vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
void main() {
    int b0 = int(aBoneIdx.x);
    int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z);
    int b3 = int(aBoneIdx.w);
    vec3 sp = xform(b0, aPos) * aBoneW.x
            + xform(b1, aPos) * aBoneW.y
            + xform(b2, aPos) * aBoneW.z
            + xform(b3, aPos) * aBoneW.w;
    float diff = max(dot(normalize(aNrm), normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
}
";

pub const G5_SKIN_FS: &str = "
VARY vec3 vColor;
void main() {
    FRAG = vec4(vColor, 1.0);
}
";

pub const G6_MULTI_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
uniform sampler2D uT0;
uniform sampler2D uT1;
uniform sampler2D uT2;
uniform sampler2D uT3;
uniform sampler2D uT4;
uniform sampler2D uT5;
uniform sampler2D uT6;
uniform sampler2D uT7;
void main() {
    float ph = uParams.x;
    vec2 px = floor(gl_FragCoord.xy);
    vec2 uv0 = (px + vec2(17.5, 29.5)) / 128.0 + vec2(ph, -ph);
    vec2 uv1 = (px + vec2(83.5, 51.5)) / 128.0 + vec2(-ph * 0.7, ph * 0.5);
    vec2 uv2 = (px + vec2(131.5, 67.5)) / 128.0 + vec2(ph * 0.3, ph * 0.8);
    vec2 uv3 = (px + vec2(211.5, 149.5)) / 128.0 + vec2(-ph * 0.4, -ph * 0.6);
    vec2 uv4 = (px - vec2(200.0, 120.0) + vec2(0.5)) / 128.0 + vec2(ph * 0.2, 0.0);
    vec2 uv5 = (px - vec2(320.0, 200.0) + vec2(0.5)) / 128.0 + vec2(0.0, ph * 0.2);
    vec2 uv6 = (floor(px * vec2(192.0 / 640.0, 144.0 / 480.0)) + vec2(0.5)) / vec2(192.0, 144.0);
    vec2 invPx = vec2(639.0 - px.x, 479.0 - px.y);
    vec2 uv7 = (floor(invPx * vec2(192.0 / 640.0, 144.0 / 480.0)) + vec2(0.5)) / vec2(192.0, 144.0);
    vec3 c = TEX(uT0, uv0).rgb * 0.16
           + TEX(uT1, uv1).rgb * 0.14
           + TEX(uT2, uv2).rgb * 0.13
           + TEX(uT3, uv3).rgb * 0.12
           + TEX(uT4, uv4).rgb * 0.11
           + TEX(uT5, uv5).rgb * 0.10
           + TEX(uT6, uv6).rgb * 0.12
           + TEX(uT7, uv7).rgb * 0.12;
    FRAG = vec4(c, 1.0);
}
";

pub const G6_FORMATS_FS: &str = "
in vec2 vUv;
uniform vec4 uParams;
uniform sampler2D uR8;
uniform sampler2D uRG8;
uniform sampler2D uRGBA8;
uniform sampler2D uSRGB;
uniform sampler2D uF16;
out vec4 fragOut;
void main() {
    float fx = gl_FragCoord.x;
    int band = clamp(int(floor(fx / 128.0)), 0, 4);
    vec2 luv = vec2((fx - float(band) * 128.0) / 128.0, gl_FragCoord.y / 480.0);
    luv = fract(luv + vec2(uParams.x, uParams.x * 0.5));
    vec3 outc = vec3(0.0);
    if (band == 0) {
        outc = texture(uR8, luv).rgb;
    } else if (band == 1) {
        outc = texture(uRG8, luv).rgb;
    } else if (band == 2) {
        outc = texture(uRGBA8, luv).rgb;
    } else if (band == 3) {
        outc = texture(uSRGB, luv).rgb;
    } else {
        vec3 hdr = texture(uF16, luv).rgb;
        outc = hdr / (vec3(1.0) + hdr);
    }
    fragOut = vec4(clamp(outc, 0.0, 1.0), 1.0);
}
";

pub const G6_MIPMAP_ES3_FS: &str = "
in vec2 vUv;
uniform vec4 uParams;
uniform sampler2D uMip;
uniform sampler2DArray uArr;
uniform samplerCube uCube;
out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int idx = cy * 4 + cx;
    vec2 luv = fract(vUv * 4.0 + vec2(uParams.x * 0.1));
    vec3 c = vec3(0.0);
    if (idx == 0) {
        c = textureLod(uMip, luv, 0.0).rgb;
    } else if (idx == 1) {
        c = textureLod(uMip, luv, 1.0).rgb;
    } else if (idx == 2) {
        c = textureLod(uMip, luv, 2.0).rgb;
    } else if (idx == 3) {
        c = textureGrad(uMip, luv, vec2(0.5, 0.0), vec2(0.0, 0.5)).rgb;
    } else if (idx >= 4 && idx <= 7) {
        c = texture(uArr, vec3(luv, float(idx - 4))).rgb;
    } else if (idx == 8) {
        c = texture(uCube, vec3(1.0, 0.0, 0.0)).rgb;
    } else if (idx == 9) {
        c = texture(uCube, vec3(-1.0, 0.0, 0.0)).rgb;
    } else if (idx == 10) {
        c = texture(uCube, vec3(0.0, 1.0, 0.0)).rgb;
    } else if (idx == 11) {
        c = texture(uCube, vec3(0.0, -1.0, 0.0)).rgb;
    } else if (idx == 12) {
        c = texture(uCube, vec3(0.0, 0.0, 1.0)).rgb;
    } else if (idx == 13) {
        c = texture(uCube, vec3(0.0, 0.0, -1.0)).rgb;
    } else if (idx == 14) {
        c = texelFetch(uMip, ivec2(2, 2), 0).rgb;
    } else {
        c = texelFetch(uMip, ivec2(1, 1), 1).rgb;
    }
    fragOut = vec4(c, 1.0);
}
";

pub const G6_MIPMAP_ES2_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
uniform sampler2D uMip;
uniform samplerCube uCube;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    int idx = int(cy * 4.0 + cx + 0.5);
    vec2 luv = fract(vUv * 4.0 + vec2(uParams.x * 0.1));
    // Exact 1 texel per pixel on a 32x32 texture -> natural LOD is 0.0, so bias selects exact mip level!
    vec2 natUv = gl_FragCoord.xy / 32.0 + vec2(uParams.x * 0.1);
    vec3 c = vec3(0.0);
    if (idx == 0 || idx == 4) {
        c = TEX(uMip, natUv, 0.0).rgb;
    } else if (idx == 1 || idx == 5) {
        c = TEX(uMip, natUv, 1.0).rgb;
    } else if (idx == 2 || idx == 6) {
        c = TEX(uMip, natUv, 2.0).rgb;
    } else if (idx == 3 || idx == 7) {
        c = TEX(uMip, natUv, 3.0).rgb;
    } else if (idx == 8 || idx == 14) {
        c = TEX_CUBE(uCube, vec3(1.0, 0.0, 0.0)).rgb;
    } else if (idx == 9) {
        c = TEX_CUBE(uCube, vec3(-1.0, 0.0, 0.0)).rgb;
    } else if (idx == 10) {
        c = TEX_CUBE(uCube, vec3(0.0, 1.0, 0.0)).rgb;
    } else if (idx == 11) {
        c = TEX_CUBE(uCube, vec3(0.0, -1.0, 0.0)).rgb;
    } else if (idx == 12 || idx == 15) {
        c = TEX_CUBE(uCube, vec3(0.0, 0.0, 1.0)).rgb;
    } else {
        c = TEX_CUBE(uCube, vec3(0.0, 0.0, -1.0)).rgb;
    }
    FRAG = vec4(c, 1.0);
}
";

pub const G7_DISCARD_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float cx = floor((gl_FragCoord.x + uParams.x) / 32.0);
    float cy = floor(gl_FragCoord.y / 32.0);
    if (mod(cx + cy, 2.0) < 0.5) {
        discard;
    }
    FRAG = vec4(220.0 / 255.0, 55.0 / 255.0, 65.0 / 255.0, 1.0);
}
";

pub fn g7_deriv_fs(d: GlDialect, has_oes_deriv: bool) -> String {
    let ext =
        if d == GlDialect::Es2 && has_oes_deriv { "#extension GL_OES_standard_derivatives : enable\n" } else { "" };
    let deriv_body = if d == GlDialect::Es2 && !has_oes_deriv {
        "float gx = kx; float gy = ky; float fw = (kx + ky) * 0.5;"
    } else {
        "float uval = gl_FragCoord.x * kx + uParams.x; float vval = gl_FragCoord.y * ky - uParams.x; float gx = abs(dFdx(uval)); float gy = abs(dFdy(vval)); float fw = fwidth(uval + vval) * 0.5;"
    };
    // Put #extension right after #version!
    let base_hdr = fs_header(d);
    let mut lines = base_hdr.lines();
    let ver = lines.next().unwrap_or("");
    let rest: Vec<&str> = lines.collect();
    format!(
        "{ver}\n{ext}{rest}\n
VARY vec2 vUv;
uniform vec4 uParams;
void main() {{
    float band = clamp(floor(gl_FragCoord.y / 80.0), 0.0, 5.0);
    float kx = 0.20;
    float ky = 0.10;
    if (band > 4.5) {{ kx = 0.75; ky = 0.25; }}
    else if (band > 3.5) {{ kx = 0.50; ky = 0.35; }}
    else if (band > 2.5) {{ kx = 0.25; ky = 0.45; }}
    else if (band > 1.5) {{ kx = 0.60; ky = 0.20; }}
    else if (band > 0.5) {{ kx = 0.40; ky = 0.15; }}
    {deriv_body}
    FRAG = vec4(clamp(vec3(gx, gy, fw), 0.0, 1.0), 1.0);
}}
",
        rest = rest.join("\n")
    )
}

pub const G8_MRT_WRITE_FS: &str = "
in vec2 vUv;
uniform vec4 uParams;
layout(location = 0) out vec4 mrt0;
layout(location = 1) out vec4 mrt1;
layout(location = 2) out vec4 mrt2;
layout(location = 3) out vec4 mrt3;
void main() {
    float p = 0.05 * fract(uParams.x);
    mrt0 = vec4(0.82 - p, 0.28 + p, 0.32, 1.0);
    mrt1 = vec4(0.26 + p, 0.78 - p, 0.42, 1.0);
    mrt2 = vec4(0.30, 0.44 + p, 0.86 - p, 1.0);
    mrt3 = vec4(2.0 + p, 3.0 - p, 0.0, 1.0);
}
";

pub const G8_MRT_RESOLVE_FS: &str = "
in vec2 vUv;
uniform sampler2D uMrt0;
uniform sampler2D uMrt1;
uniform sampler2D uMrt2;
uniform sampler2D uMrt3;
out vec4 fragOut;
void main() {
    int qx = (vUv.x >= 0.5) ? 1 : 0;
    int qy = (vUv.y >= 0.5) ? 1 : 0;
    int q = qy * 2 + qx;
    vec3 c;
    if (q == 0) {
        c = texture(uMrt0, vUv).rgb;
    } else if (q == 1) {
        c = texture(uMrt1, vUv).rgb;
    } else if (q == 2) {
        c = texture(uMrt2, vUv).rgb;
    } else {
        vec2 hdr = texture(uMrt3, vUv).rg;
        c = vec3(hdr.x / (1.0 + hdr.x), hdr.y / (1.0 + hdr.y), 0.50);
    }
    fragOut = vec4(clamp(c, 0.0, 1.0), 1.0);
}
";

pub const G8_KEEP_BASE_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
uniform vec4 uColors[16];
void main() {
    if (uParams.x > 0.5) {
        FRAG = vec4(0.15, 0.25, 0.35, 1.0);
        return;
    }
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int idx = cy * 4 + cx;
    FRAG = vec4(uColors[idx].rgb, 1.0);
}
";

pub const G9_INST_VS: &str = "
in vec2 aPos;
in vec2 aHalfOff;
in vec4 aInstColor;
in vec4 aPairTint;
flat out vec3 vColor;
void main() {
    int iid = gl_InstanceID;
    int vid = gl_VertexID;
    int col = iid % 12;
    int row = iid / 12;
    vec2 cellCenter = vec2((float(col) + 0.5) / 12.0 * 2.0 - 1.0, (float(row) + 0.5) / 8.0 * 2.0 - 1.0);
    vec2 cellHalf = vec2(0.85 / 12.0, 0.85 / 8.0);
    vec2 local = aPos + aHalfOff + vec2(0.0, float(vid & 1) * 0.0001);
    vec2 p = cellCenter + local * cellHalf;
    float idBias = float(iid % 6) * 0.04;
    vColor = clamp(aInstColor.rgb * aPairTint.rgb + vec3(idBias, 0.02, 0.0), 0.0, 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
";

pub const G9_INST_FS: &str = "
flat in vec3 vColor;
out vec4 fragOut;
void main() {
    fragOut = vec4(vColor, 1.0);
}
";
