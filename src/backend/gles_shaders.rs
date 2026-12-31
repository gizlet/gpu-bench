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

// ---- Full 27 Shaders ----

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

const G3_PREPROCESSOR_BODY: &str = r#"
#
#define GB_EMPTY
#define GB_EMPTY_FN(a, b)
#define GB_ZERO() 40.0
  #  define GB_INDENTED 160.0
#define GB_CMT /* inline */ 64.0 // trailing comment

#define GB_MT_EXPR 30.0 + 25.0 * 4.0
#define GB_MT_PAREN (30.0 + 25.0)
#define GB_MT_DECL float gb_mt_v = 18.0 * 3.0;

#define GB_SQ(v) ((v) * (v))
#define GB_MIX3(a, b, c) ((a) + (b) * 2.0 - (c))
#define GB_UNPAREN(a, b) a * b

#define GB_BASE 12.0
#define GB_DBL(x) ((x) + (x))
#define GB_QUAD(x) GB_DBL(GB_DBL(x))
#define GB_OCT_BASE GB_DBL(GB_QUAD(GB_BASE))
#define GB_CHAIN(x, y) GB_DBL(GB_MIX3(x, GB_DBL(y), GB_BASE))
#define GB_APPLY GB_DBL

#define GB_SECOND(a, b) (b)
#define GB_PAIR_DOT(u, v) dot(u, v)
#define GB_TRIPLE_PICK(a, b, c) ((a).x + (b).y + (c).z)

#define GB_OBJ_SP (x)
#define GB_OBJ_SP_ADD (x) +
#define GB_FN_NOSP(x) ((x) * 3.0 + 14.0)
#define GB_FN_VAR(x) ((x) * 5.0)

#define GB_DEF_ZERO 0
#define GB_DEF_ONE 1
#define GB_DEF_EMPTY

#define GB_N3 3
#define GB_N4 4
#define GB_SUM(a, b) ((a) + (b))

#define GB_SEL 2

#define GB_SPLICE_FN(a, b, c) \
    ((a) + \
     (b) * 2.0 + \
     (c) * 3.0)
#define GB_SPLICE_OBJ \
    (90.0 + \
     74.0)
#if (11 + \
     13) == \
    24
#define GB_SPLICE_COND 198.0
#else
#define GB_SPLICE_COND 32.0
#endif

#define GB_TOK_PART 88.0
#define GB_LINE_JOIN(x) \
    GB_DBL(x) + 46.0

#if defined(GB_DEF_ZERO) && defined GB_DEF_ZERO && !GB_DEF_ZERO
#define GB_C7_R 200.0
#else
#define GB_C7_R 40.0
#endif
#if defined(GB_DEF_EMPTY) && defined GB_DEF_EMPTY && !defined(GB_NOT_DEF) && !defined GB_NOT_DEF
#define GB_C7_G 120.0
#else
#define GB_C7_G 40.0
#endif
#if (defined(GB_DEF_ONE) + defined GB_DEF_ZERO + defined(GB_NOT_DEF)) == 2
#define GB_C7_B 84.0
#else
#define GB_C7_B 220.0
#endif

#if (2 + GB_N3 * GB_N4 == 14) && ((2 + GB_N3) * GB_N4 == 20) && (19 - 7 - 5 == 7) && (29 / 6 == 4)
#define GB_C8_R 68.0
#else
#define GB_C8_R 220.0
#endif
#if (-GB_N3 * -GB_N4 == 12) && (+7 == 7) && (GB_SUM(10, 15) == 25) && (17 % 5 == 2)
#define GB_C8_G 176.0
#else
#define GB_C8_G 40.0
#endif
#if (3 < 5) && (5 <= 5) && (7 > 4) && (7 >= 7) && (6 != 9) && !(1 == 2) && (0 || (1 && 1))
#define GB_C8_B 224.0
#else
#define GB_C8_B 40.0
#endif

#if ((1 << 4) | 0x05) == 21 && (0xF0 >> 4) == 15
#define GB_C9_R 228.0
#else
#define GB_C9_R 40.0
#endif
#if (0x3C & 0x0F) == 12 && (12 ^ 5) == 9 && ((~5) & 15) == 10
#define GB_C9_G 92.0
#else
#define GB_C9_G 220.0
#endif
#if ((0x1A + 0x06) == 32) && ((1 << (1 + 2)) == 8) && ((0xFF & ~0x0F) == 0xF0)
#define GB_C9_B 136.0
#else
#define GB_C9_B 40.0
#endif

#if 1
#define GB_C10_R 56.0
#elif 1
#error must not trigger after true #if
#define GB_C10_R 240.0
#else
#define GB_C10_R 240.0
#endif
#if GB_SEL == 1
#define GB_C10_G 40.0
#elif GB_SEL == 2
#define GB_C10_G 212.0
#elif GB_SEL == 2
#define GB_C10_G 40.0
#else
#define GB_C10_G 40.0
#endif
#if GB_SEL == 0
#define GB_C10_B 240.0
#elif GB_SEL == 1
#define GB_C10_B 240.0
#else
#define GB_C10_B 104.0
#endif

#ifdef GB_DEF_ZERO
#ifndef GB_NOT_DEF
#if 0
#ifdef GB_DEF_ONE
#error skipped nested error
#elif 1
#error skipped nested elif error
#else
#error skipped nested else error
#endif
#define GB_C11_R 240.0
#else
#define GB_C11_R 192.0
#endif
#else
#define GB_C11_R 40.0
#endif
#else
#define GB_C11_R 40.0
#endif
#ifndef GB_DEF_EMPTY
#define GB_C11_G 40.0
#else
#define GB_C11_G 148.0
#endif
#ifdef GB_NOT_DEF
#define GB_C11_B 40.0
#else
#define GB_C11_B 220.0
#endif

#if !defined(GL_EXT_nonexistent_gpubench_probe) && !defined(GL_EXT_nonexistent_gpubench_probe_dis)
#define GB_EXT_OK 172.0
#else
#define GB_EXT_OK 32.0
#endif
#if __LINE__ > 0
#define GB_LINE_OK 60.0
#else
#define GB_LINE_OK 220.0
#endif

float gb_self_fn(float v) {
    return v + 32.0;
}
#define gb_self_fn(v) (gb_self_fn((v) * 2.0) + 18.0)

VARY vec2 vUv;
uniform vec4 uParams;

void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    float cell = cy * 4.0 + cx;
    vec3 rgb = vec3(32.0);
    if (cell < 0.5) {
        GB_EMPTY_FN(1.0, 2.0)
        float c0_r = GB_EMPTY 40.0 GB_EMPTY + GB_ZERO();
        float c0_g = GB_INDENTED;
        float c0_b = GB_CMT + 128.0;
        rgb = vec3(c0_r, c0_g, c0_b);
    } else if (cell < 1.5) {
        GB_MT_DECL
        float c1_r = 2.0 * GB_MT_EXPR;
        float c1_g = 2.0 * GB_MT_PAREN;
        float c1_b = gb_mt_v + 150.0;
        rgb = vec3(c1_r, c1_g, c1_b);
    } else if (cell < 2.5) {
        float c2_r = GB_SQ(12.0);
        float c2_g = GB_MIX3(100.0, 60.0, 25.0);
        float c2_b = GB_UNPAREN(10.0 + 5.0, 2.0 + 4.0) + 40.0;
        rgb = vec3(c2_r, c2_g, c2_b);
    } else if (cell < 3.5) {
        float c3_r = GB_OCT_BASE;
        float c3_g = GB_CHAIN(30.0, 20.0);
        float c3_b = GB_APPLY(70.0);
        rgb = vec3(c3_r, c3_g, c3_b);
    } else if (cell < 4.5) {
        float c4_r = GB_PAIR_DOT(vec2(max(1.0, 6.0), min(8.0, 20.0)), vec2(15.0, 12.0));
        float c4_g = GB_TRIPLE_PICK(vec3(20.0, 1.0, 2.0), vec3(3.0, 75.0, 4.0), vec3(5.0, 6.0, 110.0));
        float c4_b = GB_SECOND(vec4(1.0, 2.0, (3.0 + 4.0), max(5.0, min(6.0, 7.0))), (clamp(max(48.0, 12.0), 0.0, 255.0) + 24.0));
        rgb = vec3(c4_r, c4_g, c4_b);
    } else if (cell < 5.5) {
        float x = 110.0;
        float GB_FN_VAR = 52.0;
        float c5_r = GB_OBJ_SP + 70.0;
        float c5_g = GB_OBJ_SP_ADD(40.0);
        float c5_b = GB_FN_NOSP(20.0) + GB_FN_VAR + GB_FN_VAR(8.0);
        rgb = vec3(c5_r, c5_g, c5_b);
    } else if (cell < 6.5) {
        float c6_r = gb_self_fn(50.0);
        float gb_self_obj = 60.0;
        #define gb_self_obj (gb_self_obj + 48.0)
        float c6_g = gb_self_obj;
        #undef gb_self_obj
        float c6_b = GB_MIX3(
            140.0,
            45.0,
            20.0
        );
        rgb = vec3(c6_r, c6_g, c6_b);
    } else if (cell < 7.5) {
        rgb = vec3(GB_C7_R, GB_C7_G, GB_C7_B);
    } else if (cell < 8.5) {
        rgb = vec3(GB_C8_R, GB_C8_G, GB_C8_B);
    } else if (cell < 9.5) {
        rgb = vec3(GB_C9_R, GB_C9_G, GB_C9_B);
    } else if (cell < 10.5) {
        rgb = vec3(GB_C10_R, GB_C10_G, GB_C10_B);
    } else if (cell < 11.5) {
        rgb = vec3(GB_C11_R, GB_C11_G, GB_C11_B);
    } else if (cell < 12.5) {
        #define GB_TMP 40.0
        #undef GB_TMP
        #undef GB_NEVER_DEFINED_NAME
        #ifdef GB_TMP
        float c12_r0 = 240.0;
        #else
        float c12_r0 = 112.0;
        #endif
        float GB_TMP = 12.0;
        #define GB_MORPH 20.0
        #undef GB_MORPH
        #define GB_MORPH(x) ((x) + 160.0)
        float c12_g = GB_MORPH(24.0);
        #undef GB_MORPH
        #define GB_MORPH 76.0
        float c12_b = GB_MORPH;
        #undef GB_MORPH
        rgb = vec3(c12_r0 + GB_TMP, c12_g, c12_b);
    } else if (cell < 13.5) {
        rgb = vec3(GB_SPLICE_FN(20.0, 30.0, 42.0), GB_SPLICE_OBJ, GB_SPLICE_COND);
    } else if (cell < 14.5) {
        float c14_r = GB_TOK_\
PART;
        float c14_g = GB_LINE_JOIN(37.0);
        float c14_b = 100.0 + \
            56.0;
        rgb = vec3(c14_r, c14_g, c14_b);
    } else {
        rgb = vec3(GB_EXT_OK, GB_VER_OK, GB_LINE_OK);
    }
    float p = floor(fract(uParams.x) * 16.0);
    FRAG = vec4(clamp(rgb + vec3(p, -p * 0.5, p * 0.5), 0.0, 255.0) / 255.0, 1.0);
}
"#;

/// Builds the GLSL preprocessor conformance shader for `d`.
/// Places `#version` on line 1 (no preceding line splice) and unknown `#extension`
/// `: warn` / `: disable` probes immediately after `#version`, before any
/// non-preprocessor tokens (`precision`, `out`, etc.) as required by the spec.
pub fn g3_preprocessor_fs(d: GlDialect) -> String {
    let base_hdr = fs_header(d);
    let mut lines = base_hdr.lines();
    let ver = lines.next().unwrap_or("");
    let rest: Vec<&str> = lines.collect();
    let ver_check = match d {
        GlDialect::Es2 => "__VERSION__ == 100 && defined(GL_ES) && GL_ES == 1",
        GlDialect::Es3 => "__VERSION__ == 300 && defined(GL_ES) && GL_ES == 1",
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => "__VERSION__ == 330 && !defined(GL_ES)",
    };
    let rest = rest.join("\n");
    let mut out = String::with_capacity(G3_PREPROCESSOR_BODY.len() + 512);
    out.push_str(ver);
    out.push('\n');
    out.push_str("#extension GL_EXT_nonexistent_gpubench_probe : warn\n");
    out.push_str("#extension GL_EXT_nonexistent_gpubench_probe_dis : disable\n");
    out.push_str(&rest);
    out.push('\n');
    out.push_str("#if ");
    out.push_str(ver_check);
    out.push_str("\n#define GB_VER_OK 216.0\n#else\n#define GB_VER_OK 32.0\n#endif\n");
    out.push_str(G3_PREPROCESSOR_BODY);
    out
}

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

/// `G5_UBO_ES2_FS` for WebGL 1, whose fragment shaders may index a uniform array
/// only with constants and loop counters: loops search for the three entries.
pub const G5_UBO_WEBGL_FS: &str = "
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
    vec3 pal = vec3(0.0);
    float sc = 0.0;
    vec3 tail = vec3(0.0);
    for (int i = 0; i < 16; i++) { if (i == pidx) { pal = uData[i].rgb; } }
    for (int i = 16; i < 48; i++) { if (i == sidx) { sc = uData[i].x; } }
    for (int i = 48; i < 64; i++) { if (i == tidx) { tail = uData[i].rgb; } }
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

/// `G8_KEEP_BASE_FS` for WebGL 1: a loop searches for the color, as in `G5_UBO_WEBGL_FS`.
pub const G8_KEEP_BASE_WEBGL_FS: &str = "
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
    vec3 color = vec3(0.0);
    for (int i = 0; i < 16; i++) { if (i == idx) { color = uColors[i].rgb; } }
    FRAG = vec4(color, 1.0);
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

// ---- G10: Extension-Accelerated Paths & Real Fallbacks ----

pub const G10_FBFETCH_BASE_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
float tri(float t) { return 1.0 - abs(fract(t) * 2.0 - 1.0); }
void main() {
    float ph = uParams.x;
    vec3 c = vec3(
        0.16 + 0.68 * vUv.x,
        0.18 + 0.64 * vUv.y,
        0.20 + 0.56 * tri(vUv.x * 1.25 + vUv.y * 0.95 + ph * 0.5)
    );
    FRAG = vec4(clamp(c, 0.0, 1.0), 1.0);
}
";

pub const G10_FBFETCH_SAMPLE_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uPrev;
uniform vec4 uParams;
float tri(float t) { return 1.0 - abs(fract(t) * 2.0 - 1.0); }
void main() {
    vec3 dst = TEX(uPrev, vUv).rgb;
    float ph = uParams.x;
    float fk = uParams.y;
    float a = vUv.x * (0.9 + 0.3 * fk) + vUv.y * (0.55 + 0.2 * fk) + ph * 0.5 + fk * 0.185;
    float b = vUv.x * (0.45 + 0.25 * fk) - vUv.y * (0.85 + 0.15 * fk) + ph * 0.35 + fk * 0.265;
    vec3 src = vec3(
        0.22 + 0.46 * tri(a),
        0.20 + 0.48 * tri(b + 0.25),
        0.24 + 0.44 * tri(a + b * 0.6 + 0.35)
    );
    vec3 res = clamp(dst * dst * 0.65 + src * (1.0 - dst * 0.5), 0.0, 1.0);
    FRAG = vec4(res, 1.0);
}
";

pub fn g10_fbfetch_ext_fs(d: GlDialect, non_coherent: bool) -> String {
    let ext =
        if non_coherent { "GL_EXT_shader_framebuffer_fetch_non_coherent" } else { "GL_EXT_shader_framebuffer_fetch" };
    let body = "
    float ph = uParams.x;
    float fk = uParams.y;
    float a = vUv.x * (0.9 + 0.3 * fk) + vUv.y * (0.55 + 0.2 * fk) + ph * 0.5 + fk * 0.185;
    float b = vUv.x * (0.45 + 0.25 * fk) - vUv.y * (0.85 + 0.15 * fk) + ph * 0.35 + fk * 0.265;
    vec3 src = vec3(
        0.22 + 0.46 * (1.0 - abs(fract(a) * 2.0 - 1.0)),
        0.20 + 0.48 * (1.0 - abs(fract(b + 0.25) * 2.0 - 1.0)),
        0.24 + 0.44 * (1.0 - abs(fract(a + b * 0.6 + 0.35) * 2.0 - 1.0))
    );
    vec3 res = clamp(dst * dst * 0.65 + src * (1.0 - dst * 0.5), 0.0, 1.0);
";
    match d {
        GlDialect::Es2 => format!(
            "#version 100\n#extension {ext} : require\n#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\nvarying vec2 vUv;\nuniform vec4 uParams;\nvoid main() {{\n    vec3 dst = gl_LastFragData[0].rgb;{body}    gl_FragColor = vec4(res, 1.0);\n}}\n"
        ),
        _ => {
            let qual = if non_coherent { "layout(noncoherent, location = 0)" } else { "layout(location = 0)" };
            format!(
                "#version 300 es\n#extension {ext} : require\nprecision highp float;\nin vec2 vUv;\nuniform vec4 uParams;\n{qual} inout vec4 fragOut;\nvoid main() {{\n    vec3 dst = fragOut.rgb;{body}    fragOut = vec4(res, 1.0);\n}}\n"
            )
        }
    }
}

pub const G10_COPY_TILE_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float ph = uParams.x;
    vec2 pix = floor(vUv * vec2(640.0, 480.0));
    vec2 tile = clamp(floor(pix / 80.0), vec2(0.0), vec2(7.0, 5.0));
    vec2 local = (pix - tile * 80.0 + 0.5) / 80.0;
    float tid = tile.y * 8.0 + tile.x;
    float r = 0.18 + 0.52 * (0.5 + 0.5 * sin(tid * 1.73 + 0.40 + ph)) + 0.18 * local.x;
    float g = 0.18 + 0.52 * (0.5 + 0.5 * sin(tid * 2.41 + 1.90 + ph * 0.7)) + 0.18 * local.y;
    float b = 0.18 + 0.52 * (0.5 + 0.5 * sin(tid * 3.17 + 3.50)) + 0.16 * (0.5 * local.x + 0.5 * local.y);
    FRAG = vec4(clamp(vec3(r, g, b), 0.0, 1.0), 1.0);
}
";

pub const G10_COPY_QUAD_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uSrc;
void main() {
    FRAG = TEX(uSrc, vUv);
}
";

pub const G10_BLEND_EXT_FS: &str = "
VARY vec2 vUv;
uniform vec4 uParams;
float tri(float t) { return 1.0 - abs(fract(t) * 2.0 - 1.0); }
void main() {
    float ph = uParams.x;
    float fk = uParams.y;
    if (uParams.z > 0.5) {
        vec3 s1 = vec3(
            0.25 + 0.40 * tri(vUv.x * 0.67 - fk * 0.11 + ph * 0.16 + 0.25),
            0.25 + 0.40 * tri(vUv.y * 0.76 + fk * 0.10),
            0.25 + 0.40 * tri((vUv.x + vUv.y) * 0.51 - fk * 0.08 + 0.25)
        );
        FRAG = vec4(s1, 1.0);
    } else {
        FRAG = vec4(
            0.14 + 0.18 * tri(vUv.x * 0.8 + fk * 0.14 + ph * 0.16),
            0.12 + 0.16 * tri(vUv.y * 0.72 + fk * 0.17 + ph * 0.11 + 0.25),
            0.10 + 0.14 * tri((vUv.x + vUv.y) * 0.6 + fk * 0.11),
            0.35 + 0.30 * tri((vUv.x - vUv.y) * 0.64 + fk * 0.13 + 0.25)
        );
    }
}
";

pub fn g10_blend_ext_dual_fs(d: GlDialect) -> String {
    let body = "
    float ph = uParams.x;
    float fk = uParams.y;
    vec4 s0 = vec4(
        0.14 + 0.18 * (1.0 - abs(fract(vUv.x * 0.8 + fk * 0.14 + ph * 0.16) * 2.0 - 1.0)),
        0.12 + 0.16 * (1.0 - abs(fract(vUv.y * 0.72 + fk * 0.17 + ph * 0.11 + 0.25) * 2.0 - 1.0)),
        0.10 + 0.14 * (1.0 - abs(fract((vUv.x + vUv.y) * 0.6 + fk * 0.11) * 2.0 - 1.0)),
        0.35 + 0.30 * (1.0 - abs(fract((vUv.x - vUv.y) * 0.64 + fk * 0.13 + 0.25) * 2.0 - 1.0))
    );
    vec4 s1 = vec4(
        0.25 + 0.40 * (1.0 - abs(fract(vUv.x * 0.67 - fk * 0.11 + ph * 0.16 + 0.25) * 2.0 - 1.0)),
        0.25 + 0.40 * (1.0 - abs(fract(vUv.y * 0.76 + fk * 0.10) * 2.0 - 1.0)),
        0.25 + 0.40 * (1.0 - abs(fract((vUv.x + vUv.y) * 0.51 - fk * 0.08 + 0.25) * 2.0 - 1.0)),
        1.0
    );
";
    match d {
        GlDialect::Es2 => format!(
            "#version 100\n#extension GL_EXT_blend_func_extended : require\n#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\nvarying vec2 vUv;\nuniform vec4 uParams;\nvoid main() {{{body}    gl_FragColor = s0;\n    gl_SecondaryFragColorEXT = s1;\n}}\n"
        ),
        GlDialect::Es3 => format!(
            "#version 300 es\n#extension GL_EXT_blend_func_extended : require\nprecision highp float;\nin vec2 vUv;\nuniform vec4 uParams;\nlayout(location = 0, index = 0) out vec4 fragOut0;\nlayout(location = 0, index = 1) out vec4 fragOut1;\nvoid main() {{{body}    fragOut0 = s0;\n    fragOut1 = s1;\n}}\n"
        ),
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => format!(
            "#version 330 core\nin vec2 vUv;\nuniform vec4 uParams;\nlayout(location = 0, index = 0) out vec4 fragOut0;\nlayout(location = 0, index = 1) out vec4 fragOut1;\nvoid main() {{{body}    fragOut0 = s0;\n    fragOut1 = s1;\n}}\n"
        ),
    }
}

// ---- G11: Real Engine Frame-Graph, Streaming Dynamic Draws & Heavy Ubershader ----

pub const G11_FG_SCENE_VS: &str = "
ATTR vec3 aPos;
ATTR vec3 aNrm;
ATTR vec3 aColor;
uniform vec4 uParams;
VARY vec3 vColor;
void main() {
    float ph = uParams.x;
    vec3 n = normalize(aNrm);
    float lit = 0.30 + 0.70 * max(n.z, 0.0);
    float jitter = (n.z < 0.99) ? (0.04 * sin(ph + aPos.x * 6.0)) : 0.0;
    vColor = clamp(aColor * lit + vec3(jitter), 0.0, 1.0);
    gl_Position = vec4(aPos, 1.0);
}
";

pub const G11_FG_SCENE_FS: &str = "
VARY vec3 vColor;
void main() {
    FRAG = vec4(vColor, 1.0);
}
";

pub const G11_FG_POST_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uT0;
uniform sampler2D uT1;
uniform vec4 uParams;
uniform vec4 uStep;
void main() {
    float m = uParams.x;
    vec2 d = uStep.xy;
    vec3 outc = vec3(0.0);
    if (m < 0.5) {
        vec3 s0 = TEX(uT0, vUv + vec2(-d.x, -d.y)).rgb;
        vec3 s1 = TEX(uT0, vUv + vec2( d.x, -d.y)).rgb;
        vec3 s2 = TEX(uT0, vUv + vec2(-d.x,  d.y)).rgb;
        vec3 s3 = TEX(uT0, vUv + vec2( d.x,  d.y)).rgb;
        outc = 0.25 * (s0 + s1 + s2 + s3);
    } else if (m < 1.5) {
        vec3 s0 = TEX(uT0, vUv + vec2(-d.x, -d.y)).rgb;
        vec3 s1 = TEX(uT0, vUv + vec2( d.x, -d.y)).rgb;
        vec3 s2 = TEX(uT0, vUv + vec2(-d.x,  d.y)).rgb;
        vec3 s3 = TEX(uT0, vUv + vec2( d.x,  d.y)).rgb;
        vec3 avg = 0.25 * (s0 + s1 + s2 + s3);
        outc = clamp(max(avg - vec3(0.55), vec3(0.0)) * 1.8, 0.0, 1.0);
    } else if (m < 2.5) {
        vec3 c0 = TEX(uT0, vUv).rgb;
        vec3 p1 = TEX(uT0, vUv + d).rgb;
        vec3 m1 = TEX(uT0, vUv - d).rgb;
        vec3 p2 = TEX(uT0, vUv + 2.0 * d).rgb;
        vec3 m2 = TEX(uT0, vUv - 2.0 * d).rgb;
        outc = clamp(c0 * 0.25 + (p1 + m1) * 0.21 + (p2 + m2) * 0.165, 0.0, 1.0);
    } else if (m < 3.5) {
        outc = TEX(uT0, vUv).rgb * 0.45;
    } else if (m < 4.5) {
        vec3 c0 = TEX(uT0, vUv).rgb;
        vec3 c1 = TEX(uT1, vUv).rgb;
        outc = clamp(c0 * 0.72 + c1 * 0.38, 0.0, 1.0);
    } else {
        outc = TEX(uT0, vUv).rgb;
    }
    FRAG = vec4(outc, 1.0);
}
";

pub const G11_STREAM_VS: &str = "
ATTR vec3 aPos;
ATTR vec4 aNorm;
ATTR vec2 aUv;
ATTR vec4 aColor;
uniform vec4 uTransform;
uniform vec4 uLightSkin[4];
VARY vec3 vNorm;
VARY vec2 vUv;
VARY vec3 vColor;
void main() {
    float act = min(abs(uLightSkin[1].w), 1.0);
    vec2 p = aPos.xy * uTransform.xy + uTransform.zw + uLightSkin[2].xy * act;
    vNorm = aNorm.xyz;
    vUv = aUv;
    vColor = aColor.rgb;
    gl_Position = vec4(p, 0.0, 1.0);
}
";

pub const G11_STREAM_FS: &str = "
VARY vec3 vNorm;
VARY vec2 vUv;
VARY vec3 vColor;
uniform vec4 uLightSkin[4];
uniform sampler2D uTex;
void main() {
    vec3 n = normalize(vNorm);
    vec3 l = normalize(uLightSkin[0].xyz);
    float diff = max(dot(n, l), 0.0);
    float lit = uLightSkin[0].w + (1.0 - uLightSkin[0].w) * diff;
    vec3 tex = TEX(uTex, vUv).rgb;
    float d2 = diff * diff;
    float d4 = d2 * d2;
    float spec = d4 * d4;
    vec3 col = clamp(tex * vColor * uLightSkin[1].rgb * lit + uLightSkin[3].rgb * spec, 0.0, 1.0);
    FRAG = vec4(col, 1.0);
}
";

pub fn g11_uber_vs(d: GlDialect) -> String {
    if d.is_es2() {
        format!(
            "{}
ATTR vec3 aPos;
ATTR vec3 aNrm;
ATTR vec2 aUv;
ATTR vec4 aBoneIdx;
ATTR vec4 aBoneW;
uniform mat4 uBones[16];
uniform vec4 uTileRect;
uniform vec4 uParams;
uniform vec4 uFlagBits0;
uniform vec4 uLightPos[3];
VARY vec4 vWorldPos;
VARY vec4 vNormFog;
VARY vec4 vUvDiff;
VARY vec4 vSpecTint;
void main() {{
    vec4 sp = vec4(aPos, 1.0);
    vec3 sn = normalize(aNrm);
    if (uFlagBits0.x > 0.5) {{
        int b0 = int(aBoneIdx.x);
        int b1 = int(aBoneIdx.y);
        int b2 = int(aBoneIdx.z);
        int b3 = int(aBoneIdx.w);
        mat4 skin = uBones[b0] * aBoneW.x
                  + uBones[b1] * aBoneW.y
                  + uBones[b2] * aBoneW.z
                  + uBones[b3] * aBoneW.w;
        sp = skin * vec4(aPos, 1.0);
        mat3 sm3 = mat3(skin[0].xyz, skin[1].xyz, skin[2].xyz);
        sn = normalize(sm3 * aNrm);
    }}
    vec3 wpos = vec3(sp.x + uTileRect.x * 0.5, sp.y + uTileRect.y * 0.5, sp.z);
    vec3 eye = vec3(0.0, 0.2, 2.5);
    vec3 toEye = eye - wpos;
    float viewDist = length(toEye);
    float fogF = clamp(exp(-viewDist * uParams.z), 0.0, 1.0);
    vec3 viewDir = normalize(toEye);
    vec3 l0 = normalize(uLightPos[0].xyz - wpos);
    vec3 l1 = normalize(uLightPos[1].xyz - wpos);
    float d0 = max(dot(sn, l0), 0.0);
    float d1 = max(dot(sn, l1), 0.0);
    vec3 hv0 = normalize(l0 + viewDir);
    vWorldPos = vec4(wpos, viewDist);
    vNormFog = vec4(sn, fogF);
    vUvDiff = vec4(aUv, d0, d1);
    vSpecTint = vec4(hv0, uParams.w);
    gl_Position = vec4(uTileRect.xy + sp.xy * uTileRect.zw, clamp(-sp.z * 0.5, -0.9, 0.9), 1.0);
}}
",
            vs_header(d)
        )
    } else {
        format!(
            "{}
in vec3 aPos;
in vec3 aNrm;
in vec2 aUv;
in vec4 aBoneIdx;
in vec4 aBoneW;
uniform mat4 uBones[16];
uniform vec4 uTileRect;
uniform vec4 uParams;
uniform int uFlags;
uniform vec4 uLightPos[3];
out vec4 vWorldPos;
out vec4 vNormFog;
out vec4 vUvDiff;
out vec4 vSpecTint;
void main() {{
    vec4 sp = vec4(aPos, 1.0);
    vec3 sn = normalize(aNrm);
    if ((uFlags & 1) != 0) {{
        int b0 = int(aBoneIdx.x);
        int b1 = int(aBoneIdx.y);
        int b2 = int(aBoneIdx.z);
        int b3 = int(aBoneIdx.w);
        mat4 skin = uBones[b0] * aBoneW.x
                  + uBones[b1] * aBoneW.y
                  + uBones[b2] * aBoneW.z
                  + uBones[b3] * aBoneW.w;
        sp = skin * vec4(aPos, 1.0);
        sn = normalize(mat3(skin) * aNrm);
    }}
    vec3 wpos = vec3(sp.x + uTileRect.x * 0.5, sp.y + uTileRect.y * 0.5, sp.z);
    vec3 eye = vec3(0.0, 0.2, 2.5);
    vec3 toEye = eye - wpos;
    float viewDist = length(toEye);
    float fogF = clamp(exp(-viewDist * uParams.z), 0.0, 1.0);
    vec3 viewDir = normalize(toEye);
    vec3 l0 = normalize(uLightPos[0].xyz - wpos);
    vec3 l1 = normalize(uLightPos[1].xyz - wpos);
    float d0 = max(dot(sn, l0), 0.0);
    float d1 = max(dot(sn, l1), 0.0);
    vec3 hv0 = normalize(l0 + viewDir);
    vWorldPos = vec4(wpos, viewDist);
    vNormFog = vec4(sn, fogF);
    vUvDiff = vec4(aUv, d0, d1);
    vSpecTint = vec4(hv0, uParams.w);
    gl_Position = vec4(uTileRect.xy + sp.xy * uTileRect.zw, clamp(-sp.z * 0.5, -0.9, 0.9), 1.0);
}}
",
            vs_es3_raw_header(d)
        )
    }
}

pub fn g11_uber_fs(d: GlDialect) -> String {
    if d.is_es2() {
        format!(
            "{}
VARY vec4 vWorldPos;
VARY vec4 vNormFog;
VARY vec4 vUvDiff;
VARY vec4 vSpecTint;
uniform vec4 uFlagBits0;
uniform float uFlagBit4;
uniform vec4 uLightPos[3];
uniform vec4 uLightCol[3];
uniform sampler2D uAlbedo;
uniform sampler2D uDetail;
void main() {{
    vec3 n = normalize(vNormFog.xyz);
    vec3 wpos = vWorldPos.xyz;
    vec3 viewDir = normalize(vec3(0.0, 0.2, 2.5) - wpos);
    vec3 texA = TEX(uAlbedo, vUvDiff.xy).rgb;
    vec3 texD = TEX(uDetail, vUvDiff.xy).rgb;
    vec3 albedo = texA * (0.72 + 0.28 * texD);

    vec3 diffAcc = albedo * 0.14;
    vec3 specAcc = vec3(0.0);
    if (uFlagBits0.y > 0.5) {{
        vec3 l0 = normalize(uLightPos[0].xyz - wpos);
        vec3 l1 = normalize(uLightPos[1].xyz - wpos);
        vec3 l2 = normalize(uLightPos[2].xyz - wpos);
        diffAcc += albedo * uLightCol[0].rgb * max(dot(n, l0), 0.0) * 0.42;
        diffAcc += albedo * uLightCol[1].rgb * max(dot(n, l1), 0.0) * 0.42;
        diffAcc += albedo * uLightCol[2].rgb * max(dot(n, l2), 0.0) * 0.42;
        if (uFlagBits0.z > 0.5) {{
            vec3 h0 = normalize(l0 + viewDir);
            vec3 h1 = normalize(l1 + viewDir);
            vec3 h2 = normalize(l2 + viewDir);
            float nh0 = max(dot(n, h0), 0.0);
            float nh1 = max(dot(n, h1), 0.0);
            float nh2 = max(dot(n, h2), 0.0);
            float p0_2 = nh0 * nh0; float p0_4 = p0_2 * p0_2; float p0_8 = p0_4 * p0_4; float p0_16 = p0_8 * p0_8; float p0_32 = p0_16 * p0_16; float p0_64 = p0_32 * p0_32;
            float p1_2 = nh1 * nh1; float p1_4 = p1_2 * p1_2; float p1_8 = p1_4 * p1_4; float p1_16 = p1_8 * p1_8; float p1_32 = p1_16 * p1_16; float p1_64 = p1_32 * p1_32;
            float p2_2 = nh2 * nh2; float p2_4 = p2_2 * p2_2; float p2_8 = p2_4 * p2_4; float p2_16 = p2_8 * p2_8; float p2_32 = p2_16 * p2_16; float p2_64 = p2_32 * p2_32;
            specAcc += uLightCol[0].rgb * (p0_16 * 0.38 + p0_64 * 0.28);
            specAcc += uLightCol[1].rgb * (p1_16 * 0.38 + p1_64 * 0.28);
            specAcc += uLightCol[2].rgb * (p2_16 * 0.38 + p2_64 * 0.28);
        }}
    }}
    vec3 rimV = vec3(0.0);
    if (uFlagBits0.z > 0.5) {{
        float r1 = clamp(1.0 - max(dot(n, viewDir), 0.0), 0.0, 1.0);
        float rf = r1 * r1 * r1;
        rimV = vec3(rf * 0.35, rf * 0.55, rf * 0.85);
    }}
    vec3 col = (diffAcc * (0.85 + 0.10 * vUvDiff.z + 0.05 * vUvDiff.w) + specAcc + rimV) * vSpecTint.w;
    if (uFlagBits0.w > 0.5) {{
        col = mix(vec3(0.22, 0.34, 0.48), col, vNormFog.w);
    }}
    if (uFlagBit4 > 0.5) {{
        mat3 grade = mat3(
            1.08, -0.03,  0.02,
            0.04,  1.05, -0.03,
           -0.04,  0.02,  1.06
        );
        vec3 g = max(grade * col, vec3(0.0));
        col = clamp((g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14), 0.0, 1.0);
    }} else {{
        col = clamp(col, 0.0, 1.0);
    }}
    FRAG = vec4(col, 1.0);
}}
",
            fs_header(d)
        )
    } else {
        format!(
            "{}
in vec4 vWorldPos;
in vec4 vNormFog;
in vec4 vUvDiff;
in vec4 vSpecTint;
uniform int uFlags;
uniform vec4 uLightPos[3];
uniform vec4 uLightCol[3];
uniform sampler2D uAlbedo;
uniform sampler2D uDetail;
out vec4 fragOut;
void main() {{
    vec3 n = normalize(vNormFog.xyz);
    vec3 wpos = vWorldPos.xyz;
    vec3 viewDir = normalize(vec3(0.0, 0.2, 2.5) - wpos);
    vec3 texA = texture(uAlbedo, vUvDiff.xy).rgb;
    vec3 texD = texture(uDetail, vUvDiff.xy).rgb;
    vec3 albedo = texA * (0.72 + 0.28 * texD);

    vec3 diffAcc = albedo * 0.14;
    vec3 specAcc = vec3(0.0);
    if ((uFlags & 2) != 0) {{
        vec3 l0 = normalize(uLightPos[0].xyz - wpos);
        vec3 l1 = normalize(uLightPos[1].xyz - wpos);
        vec3 l2 = normalize(uLightPos[2].xyz - wpos);
        diffAcc += albedo * uLightCol[0].rgb * max(dot(n, l0), 0.0) * 0.42;
        diffAcc += albedo * uLightCol[1].rgb * max(dot(n, l1), 0.0) * 0.42;
        diffAcc += albedo * uLightCol[2].rgb * max(dot(n, l2), 0.0) * 0.42;
        if ((uFlags & 4) != 0) {{
            vec3 h0 = normalize(l0 + viewDir);
            vec3 h1 = normalize(l1 + viewDir);
            vec3 h2 = normalize(l2 + viewDir);
            float nh0 = max(dot(n, h0), 0.0);
            float nh1 = max(dot(n, h1), 0.0);
            float nh2 = max(dot(n, h2), 0.0);
            float p0_2 = nh0 * nh0; float p0_4 = p0_2 * p0_2; float p0_8 = p0_4 * p0_4; float p0_16 = p0_8 * p0_8; float p0_32 = p0_16 * p0_16; float p0_64 = p0_32 * p0_32;
            float p1_2 = nh1 * nh1; float p1_4 = p1_2 * p1_2; float p1_8 = p1_4 * p1_4; float p1_16 = p1_8 * p1_8; float p1_32 = p1_16 * p1_16; float p1_64 = p1_32 * p1_32;
            float p2_2 = nh2 * nh2; float p2_4 = p2_2 * p2_2; float p2_8 = p2_4 * p2_4; float p2_16 = p2_8 * p2_8; float p2_32 = p2_16 * p2_16; float p2_64 = p2_32 * p2_32;
            specAcc += uLightCol[0].rgb * (p0_16 * 0.38 + p0_64 * 0.28);
            specAcc += uLightCol[1].rgb * (p1_16 * 0.38 + p1_64 * 0.28);
            specAcc += uLightCol[2].rgb * (p2_16 * 0.38 + p2_64 * 0.28);
        }}
    }}
    vec3 rimV = vec3(0.0);
    if ((uFlags & 4) != 0) {{
        float r1 = clamp(1.0 - max(dot(n, viewDir), 0.0), 0.0, 1.0);
        float rf = r1 * r1 * r1;
        rimV = vec3(rf * 0.35, rf * 0.55, rf * 0.85);
    }}
    vec3 col = (diffAcc * (0.85 + 0.10 * vUvDiff.z + 0.05 * vUvDiff.w) + specAcc + rimV) * vSpecTint.w;
    if ((uFlags & 8) != 0) {{
        col = mix(vec3(0.22, 0.34, 0.48), col, vNormFog.w);
    }}
    if ((uFlags & 16) != 0) {{
        mat3 grade = mat3(
            1.08, -0.03,  0.02,
            0.04,  1.05, -0.03,
           -0.04,  0.02,  1.06
        );
        vec3 g = max(grade * col, vec3(0.0));
        col = clamp((g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14), 0.0, 1.0);
    }} else {{
        col = clamp(col, 0.0, 1.0);
    }}
    fragOut = vec4(col, 1.0);
}}
",
            fs_es3_raw_header(d)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_preprocessor_shader_follows_glsl_directive_rules() {
        for d in [GlDialect::Es2, GlDialect::Es3, GlDialect::Gl33CompatEs2, GlDialect::Gl33CompatEs3] {
            let src = g3_preprocessor_fs(d);
            let mut lines = src.lines();
            let first = lines.next().expect("non-empty shader");
            assert!(first.starts_with("#version "), "{d:?}: first line must be #version, got {first:?}");
            assert!(!first.ends_with('\\'), "{d:?}: #version line must not end with backslash");

            let mut seen_non_pp = false;
            let mut ext_count = 0;
            for line in lines {
                let trimmed = line.trim_start();
                if let Some(after_hash) = trimmed.strip_prefix('#') {
                    let directive = after_hash.trim_start();
                    if directive.starts_with("extension") {
                        assert!(!seen_non_pp, "{d:?}: #extension appeared after non-preprocessor token: {line}");
                        assert!(
                            directive.contains(": warn") || directive.contains(": disable"),
                            "{d:?}: probe #extension must use warn or disable: {line}"
                        );
                        assert!(!directive.contains(": require"), "{d:?}: #extension must not use require: {line}");
                        ext_count += 1;
                    }
                    if let Some(rest) = directive
                        .strip_prefix("define")
                        .and_then(|r| r.starts_with(char::is_whitespace).then(|| r.trim_start()))
                    {
                        let name: String =
                            rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                        assert!(!name.starts_with("gl_"), "{d:?}: must not define reserved macro {name}");
                        assert!(!name.starts_with("GL_"), "{d:?}: must not define reserved macro {name}");
                        assert!(!name.contains("__"), "{d:?}: must not define macro containing __: {name}");
                    }
                } else if !trimmed.is_empty() && !trimmed.starts_with("//") {
                    seen_non_pp = true;
                }
                if trimmed.contains('\\') {
                    assert!(
                        line.ends_with('\\'),
                        "{d:?}: line splice backslash must be immediately before newline: {line:?}"
                    );
                }
            }
            assert_eq!(ext_count, 2, "{d:?}: expected both :warn and :disable #extension probes");
            assert!(!src.contains("##"), "{d:?}: GLSL does not support token-pasting ##");
            assert!(src.contains("GB_OBJ_SP (x)"), "{d:?}: missing #define F (x) object-like probe");
            assert!(src.contains("GB_FN_NOSP(x)"), "{d:?}: missing #define F(x) function-like probe");
            assert!(src.contains("GB_TOK_\\\nPART"), "{d:?}: missing token-splitting line splice");
        }
    }
}
