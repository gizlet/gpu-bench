//! The six workloads.
//!
//! Each draws one pass into the bound off-screen target (640×480, which the
//! pass clears) and can draw a verification pass whose pixels it predicts.
//! Every picture comes from integer hashes, so all devices draw the same
//! frames with the same amount of work.

use crate::gl::{self, Program};
use crate::mesh::{self, Attr, Mesh};
use crate::score::{TestId, OFFSCREEN};
use raylib_sys::{self as ffi, Color, Matrix, Texture2D, Vector3};
use std::ffi::CString;

pub const W: i32 = OFFSCREEN.0;
pub const H: i32 = OFFSCREEN.1;
const CLEAR: [u8; 4] = [12, 16, 22, 255];
const SKY: [u8; 4] = [104, 138, 170, 255];

/// A deterministic hash of `x` in `0..1`.
pub fn hash(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x >> 8) as f32 / 16_777_216.0
}

fn hash3(a: u32, b: u32, c: u32) -> f32 {
    hash(a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77) ^ c.wrapping_mul(0xc2b2_ae3d))
}

/// What a pixel of the verification pass must show.
#[derive(Clone, Debug, PartialEq)]
pub enum Expect {
    /// This color, within a tolerance per channel.
    Color([u8; 3], u8),
    /// A lit surface of this color: a multiple of it.
    Lit([f32; 3]),
}

/// A pixel of the verification pass, in framebuffer coordinates (row 0 at the bottom).
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub x: i32,
    pub y: i32,
    pub expect: Expect,
}

impl Check {
    pub fn passes(&self, rgb: [u8; 3]) -> bool {
        match &self.expect {
            Expect::Color(c, tol) => (0..3).all(|i| (rgb[i] as i32 - c[i] as i32).abs() <= *tol as i32),
            Expect::Lit(c) => {
                let p = rgb.map(|v| v as f32);
                let cc = c.map(|v| v * 255.0);
                let k = (p[0] * cc[0] + p[1] * cc[1] + p[2] * cc[2])
                    / (cc[0] * cc[0] + cc[1] * cc[1] + cc[2] * cc[2]).max(1e-6);
                (0.2..=1.2).contains(&k) && (0..3).all(|i| (p[i] - k * cc[i]).abs() <= 14.0)
            }
        }
    }
}

pub trait Workload {
    /// Units of the test's measure that one pass does (MPix, MTris, K vertices,
    /// M samples or frames).
    fn per_pass(&self) -> f64;
    /// Draws pass `i` into the bound 640×480 target.
    fn pass(&mut self, i: u64);
    /// Draws the verification pass into the bound target and says what its
    /// pixels must be.
    fn probe(&mut self) -> Vec<Check>;
    /// Draws frame `i` straight to the screen, for the native-resolution run.
    fn native(&mut self, _i: u64) {}
    /// Draws frame `i` to the screen without the test's HUD, for Store art.
    fn art(&mut self, i: u64) {
        self.native(i);
    }
}

pub fn create(id: TestId) -> Result<Box<dyn Workload>, String> {
    Ok(match id {
        TestId::Fill => Box::new(Fill::new()?),
        TestId::Alu => Box::new(Alu::new()?),
        TestId::Geom => Box::new(Geom::new()?),
        TestId::Batch => Box::new(Batch),
        TestId::Tex => Box::new(Tex::new()?),
        TestId::Scene => Box::new(Scene::new()?),
    })
}

fn clear(c: [u8; 4]) {
    unsafe {
        ffi::rlClearColor(c[0], c[1], c[2], c[3]);
        ffi::rlClearScreenBuffers();
    }
}

fn flush() {
    unsafe { ffi::rlDrawRenderBatchActive() };
}

fn program(vs: &str, fs: &str, what: &str) -> Result<Program, String> {
    Program::new(vs, fs).ok_or_else(|| format!("the driver could not compile the {what} shader"))
}

/// A texture made from `texel(x, y)`, row 0 first.
struct Image(Texture2D);

impl Image {
    fn new(size: u32, mipmaps: bool, texel: impl Fn(u32, u32) -> [u8; 4]) -> Image {
        let mut data = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                data.extend_from_slice(&texel(x, y));
            }
        }
        let format = ffi::PixelFormat::PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 as i32;
        let side = size as i32;
        let id = unsafe { ffi::rlLoadTexture(data.as_ptr().cast(), side, side, format, 1) };
        let mut tex = Texture2D { id, width: side, height: side, mipmaps: 1, format };
        unsafe {
            if mipmaps {
                ffi::GenTextureMipmaps(&mut tex);
                ffi::SetTextureFilter(tex, ffi::TextureFilter::TEXTURE_FILTER_TRILINEAR as i32);
            } else {
                ffi::SetTextureFilter(tex, ffi::TextureFilter::TEXTURE_FILTER_BILINEAR as i32);
            }
            ffi::SetTextureWrap(tex, ffi::TextureWrap::TEXTURE_WRAP_REPEAT as i32);
        }
        Image(tex)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        unsafe { ffi::rlUnloadTexture(self.0.id) };
    }
}

const QUAD_VS: &str = "
ATTR vec2 vertexPosition;
ATTR vec2 vertexTexCoord;
VARY vec2 vUv;
void main() {
    vUv = vertexTexCoord;
    gl_Position = vec4(vertexPosition, 0.0, 1.0);
}
";

// ---- Fill rate ---------------------------------------------------------

const FILL_VS: &str = "
ATTR vec2 vertexPosition;
ATTR vec2 vertexTexCoord;
uniform vec4 uLayer;
VARY vec2 vUv;
void main() {
    vUv = vertexTexCoord * uLayer.zw + uLayer.xy;
    gl_Position = vec4(vertexPosition, 0.0, 1.0);
}
";

const FILL_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uTex;
uniform vec4 uTint;
void main() {
    vec4 t = TEX(uTex, vUv);
    FRAG = vec4(t.rgb * uTint.rgb, t.a * uTint.a);
}
";

const FILL_SIZE: u32 = 256;
const LAYERS: u32 = 8;
const LAYER_ALPHA: f32 = 0.35;

fn fill_texel(x: u32, y: u32) -> [u8; 4] {
    let band = ((x + 2 * y) % 64) as f32 / 63.0;
    let tri = 1.0 - (band * 2.0 - 1.0).abs();
    let grain = hash3(x, y, 11);
    let r = 40.0 + 170.0 * tri + 40.0 * grain;
    let g = 70.0 + 120.0 * (1.0 - tri) + 50.0 * hash3(x, y, 12);
    let b = 110.0 + 100.0 * hash3(x / 8, y / 8, 13) + 40.0 * grain;
    let a = 140.0 + 115.0 * hash3(x, y, 14);
    [r, g, b, a].map(|v| v.min(255.0) as u8)
}

fn layer_tint(l: u32) -> [f32; 3] {
    const TINTS: [[f32; 3]; 8] = [
        [1.0, 0.55, 0.35],
        [0.4, 0.9, 1.0],
        [0.75, 1.0, 0.4],
        [1.0, 0.85, 0.3],
        [0.6, 0.5, 1.0],
        [0.35, 1.0, 0.75],
        [1.0, 0.45, 0.7],
        [0.9, 0.9, 0.9],
    ];
    TINTS[l as usize % 8]
}

struct Fill {
    prog: Program,
    quad: Mesh,
    tex: Image,
    u_layer: i32,
    u_tint: i32,
    u_tex: i32,
}

impl Fill {
    fn new() -> Result<Fill, String> {
        let prog = program(FILL_VS, FILL_FS, "fill-rate")?;
        let quad = mesh::quad(prog.attrib(c"vertexPosition"), prog.attrib(c"vertexTexCoord"));
        Ok(Fill {
            u_layer: prog.uniform(c"uLayer"),
            u_tint: prog.uniform(c"uTint"),
            u_tex: prog.uniform(c"uTex"),
            tex: Image::new(FILL_SIZE, false, fill_texel),
            prog,
            quad,
        })
    }

    fn draw(&self, layer: impl Fn(u32) -> [f32; 4]) {
        clear(CLEAR);
        flush();
        unsafe {
            ffi::rlEnableColorBlend();
            ffi::rlSetBlendMode(ffi::BlendMode::BLEND_ALPHA as i32);
        }
        self.prog.bind();
        gl::set_int(self.u_tex, 0);
        gl::bind_texture(0, self.tex.0.id);
        for l in 0..LAYERS {
            let t = layer_tint(l);
            gl::set_vec4(self.u_layer, layer(l));
            gl::set_vec4(self.u_tint, [t[0], t[1], t[2], LAYER_ALPHA]);
            self.quad.draw(1);
        }
        gl::unbind_textures(1);
        unsafe { ffi::rlDisableShader() };
    }
}

impl Workload for Fill {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * LAYERS as f64 / 1e6
    }

    fn pass(&mut self, i: u64) {
        let t = (i % 4096) as f32 / 4096.0;
        self.draw(|l| {
            let lf = l as f32;
            [
                hash(l * 31 + 1) + t * (1.3 + 0.21 * lf),
                hash(l * 17 + 5) - t * (0.7 + 0.17 * lf),
                1.6 + 0.12 * lf,
                1.2 + 0.09 * lf,
            ]
        });
    }

    fn probe(&mut self) -> Vec<Check> {
        // One texel per pixel, sampled at texel centers, so every layer shows
        // exactly one known texel.
        let off = |l: u32| ((l * 37) % FILL_SIZE, (l * 91 + 13) % FILL_SIZE);
        let size = FILL_SIZE as f32;
        self.draw(|l| {
            let (ox, oy) = off(l);
            [ox as f32 / size, oy as f32 / size, W as f32 / size, H as f32 / size]
        });
        [(37, 41), (301, 222), (517, 97), (128, 433)]
            .into_iter()
            .map(|(x, y)| {
                let mut dst = [CLEAR[0], CLEAR[1], CLEAR[2]].map(f32::from);
                for l in 0..LAYERS {
                    let (ox, oy) = off(l);
                    let t = fill_texel((x as u32 + ox) % FILL_SIZE, (y as u32 + oy) % FILL_SIZE);
                    let tint = layer_tint(l);
                    let a = t[3] as f32 / 255.0 * LAYER_ALPHA;
                    for c in 0..3 {
                        dst[c] = (t[c] as f32 * tint[c] * a + dst[c] * (1.0 - a)).round();
                    }
                }
                Check { x, y, expect: Expect::Color(dst.map(|v| v as u8), 8) }
            })
            .collect()
    }
}

// ---- Shader ALU --------------------------------------------------------

const ALU_FS: &str = "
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

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    v.map(|c| c / len)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The ALU shader's color at pixel center `(px, py)`, computed on the CPU.
pub fn alu_color(px: f32, py: f32, phase: f32) -> [f32; 3] {
    let aspect = W as f32 / H as f32;
    let p = ((px / W as f32 - 0.5) * aspect * 6.0, (py / H as f32 - 0.5) * 6.0);
    let (mut h, mut g, mut a) = (0.0f32, (0.0f32, 0.0f32), 0.5f32);
    for k in 0..24 {
        let fk = k as f32;
        let d = ((fk * 2.399963).cos(), (fk * 2.399963).sin());
        let f = 0.6 + 0.09 * fk;
        let s = (d.0 * p.0 + d.1 * p.1) * f + phase * (0.3 + 0.02 * fk) + fk * 1.7;
        h += a * s.sin();
        let w = a * f * s.cos();
        g.0 += w * d.0;
        g.1 += w * d.1;
        a *= 0.93;
    }
    let n = normalize([-0.35 * g.0, -0.35 * g.1, 1.0]);
    let l = normalize([0.4, 0.5, 0.75]);
    let diff = dot(n, l).max(0.0);
    let hv = normalize([l[0], l[1], l[2] + 1.0]);
    let spec = dot(n, hv).max(0.0).powf(12.0);
    let lit = 0.25 + 0.75 * diff;
    [0.0f32, 2.1, 4.2].map(|o| (0.5 + 0.5 * (o + 1.3 * h).cos()) * lit + 0.3 * spec)
}

fn to_u8(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

struct Alu {
    prog: Program,
    quad: Mesh,
    u_params: i32,
}

impl Alu {
    fn new() -> Result<Alu, String> {
        let prog = program(QUAD_VS, ALU_FS, "shader ALU")?;
        let quad = mesh::quad(prog.attrib(c"vertexPosition"), prog.attrib(c"vertexTexCoord"));
        Ok(Alu { u_params: prog.uniform(c"uParams"), prog, quad })
    }

    fn draw(&self, phase: f32) {
        clear(CLEAR);
        flush();
        unsafe { ffi::rlDisableColorBlend() };
        self.prog.bind();
        gl::set_vec4(self.u_params, [phase, W as f32 / H as f32, 0.0, 0.0]);
        self.quad.draw(1);
        unsafe {
            ffi::rlDisableShader();
            ffi::rlEnableColorBlend();
        }
    }
}

impl Workload for Alu {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }

    fn pass(&mut self, i: u64) {
        self.draw((i % 512) as f32 * 0.05);
    }

    fn probe(&mut self) -> Vec<Check> {
        self.draw(0.0);
        [(53, 61), (322, 240), (590, 77), (140, 420)]
            .into_iter()
            .map(|(x, y)| {
                let at = |dx: i32, dy: i32| to_u8(alu_color((x + dx) as f32 + 0.5, (y + dy) as f32 + 0.5, 0.0));
                let center = at(0, 0);
                // Allow for the color changing quickly around the pixel.
                let spread = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                    .into_iter()
                    .flat_map(|(dx, dy)| {
                        let n = at(dx, dy);
                        (0..3).map(move |c| (n[c] as i32 - center[c] as i32).unsigned_abs())
                    })
                    .max()
                    .unwrap_or(0);
                Check { x, y, expect: Expect::Color(center, (8 + spread).min(64) as u8) }
            })
            .collect()
    }
}

// ---- 3D geometry -------------------------------------------------------

const ROCK_VS: &str = "
ATTR vec3 vertexPosition;
ATTR vec3 vertexNormal;
ATTR vec4 instOffset;
ATTR vec4 instColor;
uniform mat4 uViewProj;
uniform vec4 uTime;
uniform vec4 uEye;
VARY vec3 vColor;
VARY float vFog;
void main() {
    float ang = uTime.x + instColor.a;
    float c = cos(ang);
    float s = sin(ang);
    vec3 p = vertexPosition * instOffset.w;
    p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    vec3 n = vec3(c * vertexNormal.x + s * vertexNormal.z, vertexNormal.y, -s * vertexNormal.x + c * vertexNormal.z);
    float hemi = 0.5 + 0.5 * n.y;
    float diff = max(dot(n, normalize(vec3(0.35, 0.8, 0.45))), 0.0);
    vColor = instColor.rgb * (0.3 + 0.25 * hemi + 0.55 * diff);
    vec3 w = p + instOffset.xyz;
    vFog = uEye.w * clamp((length(w - uEye.xyz) - 14.0) / 26.0, 0.0, 0.85);
    gl_Position = uViewProj * vec4(w, 1.0);
}
";

const ROCK_FS: &str = "
VARY vec3 vColor;
VARY float vFog;
uniform vec4 uSky;
void main() {
    FRAG = vec4(mix(vColor, uSky.rgb, vFog), 1.0);
}
";

const GEOM_PALETTE: [[f32; 3]; 6] = [
    [0.90, 0.30, 0.22],
    [0.25, 0.80, 0.35],
    [0.25, 0.45, 0.90],
    [0.88, 0.75, 0.20],
    [0.70, 0.30, 0.85],
    [0.20, 0.80, 0.80],
];
const GEOM_COLS: u32 = 12;
const GEOM_COUNT: u32 = 68;
const GEOM_SPACING: f32 = 2.6;
/// The farthest a rock's surface reaches from its center, per unit of scale.
const ROCK_REACH: f32 = 1.15;

type Instance = ([f32; 4], [f32; 4]);

fn geom_instances() -> Vec<Instance> {
    (0..GEOM_COUNT)
        .map(|n| {
            let (row, col) = (n / GEOM_COLS, n % GEOM_COLS);
            let x = (col as f32 - (GEOM_COLS - 1) as f32 / 2.0) * GEOM_SPACING + (hash3(n, 1, 0) - 0.5) * 0.4;
            let z = -(row as f32) * GEOM_SPACING + (hash3(n, 2, 0) - 0.5) * 0.4;
            let scale = 0.7 + 0.3 * hash3(n, 3, 0);
            let c = GEOM_PALETTE[(n % 6) as usize];
            ([x, 0.0, z, scale], [c[0], c[1], c[2], hash3(n, 4, 0) * std::f32::consts::TAU])
        })
        .collect()
}

fn v3(x: f32, y: f32, z: f32) -> Vector3 {
    Vector3 { x, y, z }
}

fn view_proj(eye: Vector3, target: Vector3, fovy_deg: f32, aspect: f32) -> Matrix {
    unsafe {
        let view = ffi::MatrixLookAt(eye, target, v3(0.0, 1.0, 0.0));
        let proj = ffi::MatrixPerspective((fovy_deg as f64).to_radians(), aspect as f64, 0.5, 120.0);
        ffi::MatrixMultiply(view, proj)
    }
}

/// Where `p` lands in a `w`×`h` framebuffer (row 0 at the bottom), and its clip w.
fn project(m: &Matrix, p: [f32; 3], w: f32, h: f32) -> Option<(f32, f32, f32)> {
    let cw = m.m3 * p[0] + m.m7 * p[1] + m.m11 * p[2] + m.m15;
    if cw <= 0.01 {
        return None;
    }
    let cx = m.m0 * p[0] + m.m4 * p[1] + m.m8 * p[2] + m.m12;
    let cy = m.m1 * p[0] + m.m5 * p[1] + m.m9 * p[2] + m.m13;
    Some(((cx / cw * 0.5 + 0.5) * w, (cy / cw * 0.5 + 0.5) * h, cw))
}

/// A static rock mesh drawn once per instance.
struct Rocks {
    prog: Program,
    mesh: Mesh,
    count: i32,
    tris: usize,
    u_vp: i32,
    u_time: i32,
    u_eye: i32,
    u_sky: i32,
}

impl Rocks {
    fn new(segments: u32, rings: u32, instances: &[Instance]) -> Result<Rocks, String> {
        let prog = program(ROCK_VS, ROCK_FS, "3D geometry")?;
        let (pos, nrm, idx) = mesh::rock(segments, rings, 7);
        let offsets: Vec<f32> = instances.iter().flat_map(|i| i.0).collect();
        let colors: Vec<f32> = instances.iter().flat_map(|i| i.1).collect();
        let mesh = Mesh::new(
            &[
                Attr { loc: prog.attrib(c"vertexPosition"), data: &pos, comps: 3, divisor: 0 },
                Attr { loc: prog.attrib(c"vertexNormal"), data: &nrm, comps: 3, divisor: 0 },
                Attr { loc: prog.attrib(c"instOffset"), data: &offsets, comps: 4, divisor: 1 },
                Attr { loc: prog.attrib(c"instColor"), data: &colors, comps: 4, divisor: 1 },
            ],
            &idx,
        );
        Ok(Rocks {
            u_vp: prog.uniform(c"uViewProj"),
            u_time: prog.uniform(c"uTime"),
            u_eye: prog.uniform(c"uEye"),
            u_sky: prog.uniform(c"uSky"),
            count: instances.len() as i32,
            tris: idx.len() / 3 * instances.len(),
            prog,
            mesh,
        })
    }

    /// Draws with depth testing on; `fog` 0 or 1.
    fn draw(&self, vp: Matrix, eye: Vector3, angle: f32, fog: f32) {
        self.prog.bind();
        gl::set_matrix(self.u_vp, vp);
        gl::set_vec4(self.u_time, [angle, 0.0, 0.0, 0.0]);
        gl::set_vec4(self.u_eye, [eye.x, eye.y, eye.z, fog]);
        gl::set_vec4(self.u_sky, SKY.map(|c| c as f32 / 255.0));
        self.mesh.draw(self.count);
        unsafe { ffi::rlDisableShader() };
    }
}

fn begin_3d() {
    flush();
    unsafe {
        ffi::rlEnableDepthTest();
        ffi::rlEnableBackfaceCulling();
        ffi::rlDisableColorBlend();
    }
}

fn end_3d() {
    unsafe {
        ffi::rlEnableColorBlend();
        ffi::rlDisableDepthTest();
    }
}

struct Geom {
    rocks: Rocks,
    instances: Vec<Instance>,
}

const GEOM_EYE: [f32; 3] = [0.0, 9.0, 16.0];
const GEOM_TARGET: [f32; 3] = [0.0, 0.0, -5.0];
const GEOM_FOV: f32 = 50.0;

impl Geom {
    fn new() -> Result<Geom, String> {
        let instances = geom_instances();
        Ok(Geom { rocks: Rocks::new(16, 12, &instances)?, instances })
    }

    fn vp() -> Matrix {
        let [ex, ey, ez] = GEOM_EYE;
        let [tx, ty, tz] = GEOM_TARGET;
        view_proj(v3(ex, ey, ez), v3(tx, ty, tz), GEOM_FOV, W as f32 / H as f32)
    }

    fn draw(&self, angle: f32) {
        clear(SKY);
        begin_3d();
        let [ex, ey, ez] = GEOM_EYE;
        self.rocks.draw(Self::vp(), v3(ex, ey, ez), angle, 0.0);
        end_3d();
    }
}

/// Sky pixels no rock can reach, from `candidates` (framebuffer coordinates).
fn clear_of(instances: &[Instance], vp: &Matrix, fovy_deg: f32, candidates: &[(i32, i32)]) -> Option<(i32, i32)> {
    let focal = H as f32 / 2.0 / (fovy_deg.to_radians() / 2.0).tan();
    candidates.iter().copied().find(|&(x, y)| {
        instances.iter().all(|(o, _)| match project(vp, [o[0], o[1], o[2]], W as f32, H as f32) {
            Some((px, py, cw)) => {
                let reach = ROCK_REACH * o[3] * focal / cw + 4.0;
                (px - x as f32).hypot(py - y as f32) > reach
            }
            None => true,
        })
    })
}

impl Workload for Geom {
    fn per_pass(&self) -> f64 {
        self.rocks.tris as f64 / 1e6
    }

    fn pass(&mut self, i: u64) {
        self.draw((i % 720) as f32 * std::f32::consts::TAU / 720.0);
    }

    fn probe(&mut self) -> Vec<Check> {
        self.draw(0.0);
        let vp = Self::vp();
        let front: Vec<(i32, i32, [f32; 3])> = self
            .instances
            .iter()
            .take(GEOM_COLS as usize)
            .filter_map(|(o, c)| {
                let (x, y, _) = project(&vp, [o[0], o[1], o[2]], W as f32, H as f32)?;
                ((30.0..W as f32 - 30.0).contains(&x) && (30.0..H as f32 - 30.0).contains(&y)).then_some((
                    x as i32,
                    y as i32,
                    [c[0], c[1], c[2]],
                ))
            })
            .collect();
        let step = (front.len() / 4).max(1);
        let mut checks: Vec<Check> =
            front.iter().step_by(step).take(4).map(|&(x, y, c)| Check { x, y, expect: Expect::Lit(c) }).collect();
        let sky = [SKY[0], SKY[1], SKY[2]];
        let corners = [(4, H - 4), (W - 4, H - 4), (W / 2, H - 4), (4, 4), (W - 4, 4)];
        if let Some((x, y)) = clear_of(&self.instances, &vp, GEOM_FOV, &corners) {
            checks.push(Check { x, y, expect: Expect::Color(sky, 3) });
        }
        checks
    }
}

// ---- 2D batching -------------------------------------------------------

const REGIONS: u32 = 32;
const QUADS: u32 = 28;
const REGION_COLS: u32 = 8;

fn region(r: u32) -> (i32, i32, i32, i32) {
    let (w, h) = (W / REGION_COLS as i32, H / (REGIONS / REGION_COLS) as i32);
    ((r % REGION_COLS) as i32 * w, (r / REGION_COLS) as i32 * h, w, h)
}

/// Quad `q` of region `r` in pass `seed`: x, y, w, h (y down) and color.
fn batch_quad(seed: u32, r: u32, q: u32) -> (f32, f32, f32, f32, [u8; 3]) {
    let (rx, ry, rw, rh) = region(r);
    let k = r * 64 + q;
    let w = 14.0 + 30.0 * hash3(seed, k, 1);
    let h = 14.0 + 30.0 * hash3(seed, k, 2);
    // Up to 12 pixels outside the region, so the scissor has work to do.
    let x = rx as f32 - 12.0 + (rw as f32 + 24.0 - w) * hash3(seed, k, 3);
    let y = ry as f32 - 12.0 + (rh as f32 + 24.0 - h) * hash3(seed, k, 4);
    let color = [5, 6, 7].map(|s| (30.0 + 220.0 * hash3(seed, k, s)) as u8);
    (x, y, w, h, color)
}

struct Batch;

impl Batch {
    fn draw(seed: u32) {
        clear(CLEAR);
        flush();
        unsafe {
            ffi::rlDisableBackfaceCulling();
            for r in 0..REGIONS {
                let (rx, ry, rw, rh) = region(r);
                ffi::BeginScissorMode(rx, ry, rw, rh);
                ffi::rlSetTexture(ffi::rlGetTextureIdDefault());
                ffi::rlBegin(ffi::RL_QUADS as i32);
                for q in 0..QUADS {
                    let (x, y, w, h, c) = batch_quad(seed, r, q);
                    ffi::rlColor4ub(c[0], c[1], c[2], 255);
                    ffi::rlTexCoord2f(0.5, 0.5);
                    ffi::rlVertex2f(x, y);
                    ffi::rlVertex2f(x, y + h);
                    ffi::rlVertex2f(x + w, y + h);
                    ffi::rlVertex2f(x + w, y);
                }
                ffi::rlEnd();
                ffi::EndScissorMode();
            }
            ffi::rlEnableBackfaceCulling();
        }
    }
}

impl Workload for Batch {
    fn per_pass(&self) -> f64 {
        (REGIONS * QUADS * 4) as f64 / 1000.0
    }

    fn pass(&mut self, i: u64) {
        Batch::draw((i % 65_536) as u32);
    }

    fn probe(&mut self) -> Vec<Check> {
        Batch::draw(0);
        let mut checks = Vec::new();
        for r in [3, 12, 21, 30] {
            let (rx, ry, rw, rh) = region(r);
            for q in (0..QUADS).rev() {
                let (x, y, w, h, color) = batch_quad(0, r, q);
                let (px, py) = ((x + w / 2.0).floor() as i32, (y + h / 2.0).floor() as i32);
                let inside = px >= rx + 3 && px < rx + rw - 3 && py >= ry + 3 && py < ry + rh - 3;
                // The 6×6 square around the pixel must be this quad's and no later one's.
                let around = |x: f32, y: f32, w: f32, h: f32| {
                    x < (px + 3) as f32 && x + w > (px - 3) as f32 && y < (py + 3) as f32 && y + h > (py - 3) as f32
                };
                let covered = (q + 1..QUADS).any(|later| {
                    let (lx, ly, lw, lh, _) = batch_quad(0, r, later);
                    around(lx, ly, lw, lh)
                });
                if inside && !covered {
                    checks.push(Check { x: px, y: H - 1 - py, expect: Expect::Color(color, 3) });
                    break;
                }
            }
        }
        checks
    }
}

// ---- Texture bandwidth -------------------------------------------------

const TEX_FS: &str = "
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

const TEX_SIZE: u32 = 1024;

fn tex_a_texel(x: u32, y: u32) -> [u8; 4] {
    // Cells of color with per-texel grain, so no texel repeats its neighbors
    // and compressed framebuffers or caches cannot shortcut the reads.
    let cell = hash3(x / 16, y / 16, 21);
    let grain = hash3(x, y, 22);
    [
        (40.0 + 150.0 * cell + 60.0 * grain) as u8,
        (60.0 + 120.0 * hash3(x / 16, y / 16, 23) + 70.0 * hash3(x, y, 24)) as u8,
        (90.0 + 100.0 * (1.0 - cell) + 60.0 * hash3(x, y, 25)) as u8,
        255,
    ]
}

fn tex_b_texel(x: u32, y: u32) -> [u8; 4] {
    let stripe = ((x + y) / 24 % 2) as f32;
    [
        (70.0 + 80.0 * stripe + 100.0 * hash3(x, y, 31)) as u8,
        (50.0 + 60.0 * hash3(x / 32, y / 32, 32) + 140.0 * hash3(x, y, 33)) as u8,
        (120.0 - 60.0 * stripe + 130.0 * hash3(x, y, 34)) as u8,
        255,
    ]
}

struct Tex {
    prog: Program,
    quad: Mesh,
    a: Image,
    b: Image,
    u: [i32; 5],
}

impl Tex {
    fn new() -> Result<Tex, String> {
        let prog = program(QUAD_VS, TEX_FS, "texture")?;
        let quad = mesh::quad(prog.attrib(c"vertexPosition"), prog.attrib(c"vertexTexCoord"));
        let u = [c"uTexA", c"uTexB", c"uScale", c"uOffA", c"uOffB"].map(|n| prog.uniform(n));
        Ok(Tex {
            a: Image::new(TEX_SIZE, true, tex_a_texel),
            b: Image::new(TEX_SIZE, true, tex_b_texel),
            prog,
            quad,
            u,
        })
    }

    fn draw(&self, scale: [f32; 4], off_a: [f32; 4], off_b: [f32; 4]) {
        clear(CLEAR);
        flush();
        unsafe { ffi::rlDisableColorBlend() };
        self.prog.bind();
        gl::set_int(self.u[0], 0);
        gl::set_int(self.u[1], 1);
        gl::set_vec4(self.u[2], scale);
        gl::set_vec4(self.u[3], off_a);
        gl::set_vec4(self.u[4], off_b);
        gl::bind_texture(0, self.a.0.id);
        gl::bind_texture(1, self.b.0.id);
        self.quad.draw(1);
        gl::unbind_textures(2);
        unsafe {
            ffi::rlDisableShader();
            ffi::rlEnableColorBlend();
        }
    }
}

impl Workload for Tex {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * 4.0 / 1e6
    }

    fn pass(&mut self, i: u64) {
        // About 1.6 texels a pixel: trilinear filtering between levels 0 and 1.
        let t = (i % 997) as f32;
        let (sx, sy) = (W as f32 * 1.6 / TEX_SIZE as f32, H as f32 * 1.6 / TEX_SIZE as f32);
        self.draw(
            [sx, sy, sx * 1.07, sy * 1.07],
            [t * 0.0137, t * 0.0071, 0.31 + t * 0.0093, 0.62 - t * 0.0057],
            [0.17 - t * 0.0061, 0.44 + t * 0.0113, 0.83 + t * 0.0049, 0.08 + t * 0.0089],
        );
    }

    fn probe(&mut self) -> Vec<Check> {
        // One texel per pixel at texel centers: four exact texels per pixel.
        let size = TEX_SIZE as f32;
        let offs = [(0u32, 0u32), (311, 97), (53, 401), (777, 13)];
        let o = |i: usize| [offs[i].0 as f32 / size, offs[i].1 as f32 / size];
        let (sx, sy) = (W as f32 / size, H as f32 / size);
        self.draw([sx, sy, sx, sy], [o(0)[0], o(0)[1], o(1)[0], o(1)[1]], [o(2)[0], o(2)[1], o(3)[0], o(3)[1]]);
        [(11, 17), (333, 251), (604, 9), (95, 466)]
            .into_iter()
            .map(|(x, y)| {
                let at = |i: usize| ((x as u32 + offs[i].0) % TEX_SIZE, (y as u32 + offs[i].1) % TEX_SIZE);
                let texels = [
                    tex_a_texel(at(0).0, at(0).1),
                    tex_a_texel(at(1).0, at(1).1),
                    tex_b_texel(at(2).0, at(2).1),
                    tex_b_texel(at(3).0, at(3).1),
                ];
                let rgb = [0, 1, 2].map(|c| (texels.iter().map(|t| t[c] as f32).sum::<f32>() / 4.0).round() as u8);
                Check { x, y, expect: Expect::Color(rgb, 6) }
            })
            .collect()
    }
}

// ---- Combined scene ----------------------------------------------------

const GROUND_VS: &str = "
ATTR vec3 vertexPosition;
uniform mat4 uViewProj;
VARY vec2 vXZ;
void main() {
    vXZ = vertexPosition.xz;
    gl_Position = uViewProj * vec4(vertexPosition, 1.0);
}
";

const GROUND_FS: &str = "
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

const SCENE_ROCKS: u32 = 64;
const SCENE_FOV: f32 = 55.0;
const SCENE_PALETTE: [[f32; 3]; 5] =
    [[0.62, 0.52, 0.42], [0.48, 0.55, 0.62], [0.72, 0.45, 0.32], [0.45, 0.60, 0.40], [0.66, 0.62, 0.50]];
const PARTICLES: u32 = 320;
const HUD_PANEL: [u8; 3] = [18, 26, 38];

fn scene_instances() -> Vec<Instance> {
    (0..SCENE_ROCKS)
        .map(|n| {
            let r = 3.0 + 12.0 * ((n as f32 + 0.5) / SCENE_ROCKS as f32).sqrt();
            let a = n as f32 * 2.399963;
            let scale = 0.8 + 0.6 * hash3(n, 41, 0);
            let c = SCENE_PALETTE[(n % 5) as usize];
            ([r * a.cos(), scale * 0.55, r * a.sin(), scale], [c[0], c[1], c[2], hash3(n, 42, 0) * 6.283])
        })
        .collect()
}

struct Scene {
    rocks: Rocks,
    ground: Program,
    ground_mesh: Mesh,
    g_vp: i32,
    g_eye: i32,
    g_sky: i32,
    instances: Vec<Instance>,
}

impl Scene {
    fn new() -> Result<Scene, String> {
        let instances = scene_instances();
        let ground = program(GROUND_VS, GROUND_FS, "ground")?;
        let s = 40.0;
        let pos = [-s, 0.0, -s, s, 0.0, -s, s, 0.0, s, -s, 0.0, s];
        let ground_mesh = Mesh::new(
            &[Attr { loc: ground.attrib(c"vertexPosition"), data: &pos, comps: 3, divisor: 0 }],
            &[0, 2, 1, 0, 3, 2],
        );
        Ok(Scene {
            rocks: Rocks::new(14, 10, &instances)?,
            g_vp: ground.uniform(c"uViewProj"),
            g_eye: ground.uniform(c"uEye"),
            g_sky: ground.uniform(c"uSky"),
            ground,
            ground_mesh,
            instances,
        })
    }

    fn camera(i: u64) -> (Vector3, Vector3) {
        let a = (i % 4096) as f32 * 0.012;
        (v3(a.cos() * 18.0, 7.0, a.sin() * 18.0), v3(0.0, 1.0, 0.0))
    }

    /// Draws frame `i` into the bound framebuffer: `w`×`h` 2D units, `aspect` for 3D.
    fn render(&self, i: u64, w: f32, h: f32, aspect: f32, hud: bool) {
        clear(SKY);
        let (eye, target) = Self::camera(i);
        let vp = view_proj(eye, target, SCENE_FOV, aspect);
        begin_3d();
        self.ground.bind();
        gl::set_matrix(self.g_vp, vp);
        gl::set_vec4(self.g_eye, [eye.x, eye.y, eye.z, 1.0]);
        gl::set_vec4(self.g_sky, SKY.map(|c| c as f32 / 255.0));
        self.ground_mesh.draw(1);
        unsafe { ffi::rlDisableShader() };
        self.rocks.draw(vp, eye, (i % 720) as f32 * 0.004, 1.0);
        end_3d();
        if !hud {
            unsafe { ffi::rlEnableBackfaceCulling() };
            return;
        }

        // Sparks in the sky band and a HUD, through raylib's 2D batch.
        let (kx, ky) = (w / W as f32, h / H as f32);
        unsafe {
            ffi::rlDisableBackfaceCulling();
            ffi::rlSetBlendMode(ffi::BlendMode::BLEND_ADDITIVE as i32);
            ffi::rlSetTexture(ffi::rlGetTextureIdDefault());
            ffi::rlBegin(ffi::RL_QUADS as i32);
            for n in 0..PARTICLES {
                let speed = 0.6 + 1.4 * hash3(n, 51, 0);
                let x = (hash3(n, 52, 0) * 560.0 + i as f32 * speed) % 560.0;
                let y = 30.0 + (hash3(n, 53, 0) * 190.0 + i as f32 * 0.35 * speed) % 190.0;
                let s = 3.0 + 4.0 * hash3(n, 54, 0);
                ffi::rlColor4ub(
                    255,
                    (170.0 + 70.0 * hash3(n, 55, 0)) as u8,
                    (80.0 + 70.0 * hash3(n, 56, 0)) as u8,
                    150,
                );
                ffi::rlTexCoord2f(0.5, 0.5);
                ffi::rlVertex2f(x * kx, y * ky);
                ffi::rlVertex2f(x * kx, (y + s) * ky);
                ffi::rlVertex2f((x + s) * kx, (y + s) * ky);
                ffi::rlVertex2f((x + s) * kx, y * ky);
            }
            ffi::rlEnd();
            ffi::rlSetBlendMode(ffi::BlendMode::BLEND_ALPHA as i32);

            let rect = |x: f32, y: f32, rw: f32, rh: f32, c: Color| {
                ffi::DrawRectangleRec(ffi::Rectangle { x: x * kx, y: y * ky, width: rw * kx, height: rh * ky }, c)
            };
            let text = |s: &str, x: f32, y: f32, size: f32, c: Color| {
                if let Ok(s) = CString::new(s) {
                    ffi::DrawText(s.as_ptr(), (x * kx) as i32, (y * ky) as i32, (size * ky).round() as i32, c);
                }
            };
            let [pr, pg, pb] = HUD_PANEL;
            rect(12.0, H as f32 - 64.0, 220.0, 52.0, Color { r: pr, g: pg, b: pb, a: 255 });
            text("GPU BENCH", 24.0, H as f32 - 58.0, 20.0, Color { r: 163, g: 230, b: 53, a: 255 });
            text(
                &format!("FRAME {:05}", i % 100_000),
                24.0,
                H as f32 - 34.0,
                10.0,
                Color { r: 200, g: 210, b: 225, a: 255 },
            );
            rect(12.0, 12.0, 150.0, 30.0, Color { r: 0, g: 0, b: 0, a: 120 });
            text("SCENE", 22.0, 18.0, 20.0, Color { r: 230, g: 237, b: 246, a: 255 });
            for b in 0..10u32 {
                let bh = 8.0 + 34.0 * hash3(b, (i / 6) as u32, 61);
                rect(440.0 + b as f32 * 19.0, H as f32 - 14.0 - bh, 14.0, bh, Color { r: 34, g: 211, b: 238, a: 200 });
            }
            flush();
            ffi::rlEnableBackfaceCulling();
        }
    }
}

impl Workload for Scene {
    fn per_pass(&self) -> f64 {
        1.0
    }

    fn pass(&mut self, i: u64) {
        self.render(i, W as f32, H as f32, W as f32 / H as f32, true);
    }

    fn probe(&mut self) -> Vec<Check> {
        self.render(0, W as f32, H as f32, W as f32 / H as f32, true);
        let mut checks = vec![
            // Inside the HUD panel, right of its text.
            Check { x: 210, y: 23, expect: Expect::Color(HUD_PANEL, 3) },
            // The sky's top-right corner, clear of sparks and the HUD.
            Check { x: W - 6, y: H - 6, expect: Expect::Color([SKY[0], SKY[1], SKY[2]], 3) },
        ];
        // The nearest rock below the sparks and clear of fog shows its own color.
        let (eye, target) = Self::camera(0);
        let vp = view_proj(eye, target, SCENE_FOV, W as f32 / H as f32);
        let mut near: Vec<_> = self
            .instances
            .iter()
            .filter_map(|(o, c)| {
                let d = ((o[0] - eye.x).powi(2) + (o[1] - eye.y).powi(2) + (o[2] - eye.z).powi(2)).sqrt();
                let (x, y, _) = project(&vp, [o[0], o[1], o[2]], W as f32, H as f32)?;
                Some((d, x, y, [c[0], c[1], c[2]]))
            })
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(&(d, x, y, c)) = near.first() {
            let in_band = (24.0..W as f32 - 24.0).contains(&x) && (80.0..H as f32 - 232.0).contains(&y);
            let clear_of_hud = !(x < 240.0 && y < 80.0) && !(x > 430.0 && y < 64.0);
            if d + ROCK_REACH * 1.4 < 14.0 && in_band && clear_of_hud {
                checks.push(Check { x: x as i32, y: y as i32, expect: Expect::Lit(c) });
            }
        }
        checks
    }

    fn native(&mut self, i: u64) {
        let (w, h) = unsafe { (ffi::GetScreenWidth() as f32, ffi::GetScreenHeight() as f32) };
        let (rw, rh) = unsafe { (ffi::GetRenderWidth() as f32, ffi::GetRenderHeight() as f32) };
        self.render(i, w, h, rw / rh.max(1.0), true);
    }

    fn art(&mut self, i: u64) {
        let (w, h) = unsafe { (ffi::GetScreenWidth() as f32, ffi::GetScreenHeight() as f32) };
        let (rw, rh) = unsafe { (ffi::GetRenderWidth() as f32, ffi::GetRenderHeight() as f32) };
        self.render(i, w, h, rw / rh.max(1.0), false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_spread_and_deterministic() {
        let values: Vec<f32> = (0..10_000).map(hash).collect();
        assert!(values.iter().all(|v| (0.0..1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
        assert_eq!(hash(12345), hash(12345));
    }

    #[test]
    fn lit_check_accepts_shaded_colors_only() {
        let c = Check { x: 0, y: 0, expect: Expect::Lit([0.9, 0.3, 0.22]) };
        assert!(c.passes([160, 53, 39]));
        assert!(c.passes([229, 76, 56]));
        assert!(!c.passes([53, 160, 39]));
        assert!(!c.passes([0, 0, 0]));
    }

    #[test]
    fn batch_probe_finds_visible_quads() {
        // Uses only the CPU side of the probe.
        let mut checks = 0;
        for r in [3, 12, 21, 30] {
            let (rx, ry, rw, rh) = region(r);
            for q in (0..QUADS).rev() {
                let (x, y, w, h, _) = batch_quad(0, r, q);
                let (px, py) = ((x + w / 2.0) as i32, (y + h / 2.0) as i32);
                if px >= rx + 3 && px < rx + rw - 3 && py >= ry + 3 && py < ry + rh - 3 {
                    checks += 1;
                    break;
                }
            }
        }
        assert_eq!(checks, 4);
    }

    #[test]
    fn alu_reference_stays_in_range() {
        for (x, y) in [(0.5, 0.5), (320.5, 240.5), (639.5, 479.5)] {
            let c = alu_color(x, y, 0.0);
            assert!(c.iter().all(|v| (0.0..=1.4).contains(v)), "{c:?}");
        }
    }

    #[test]
    fn region_grid_covers_the_target() {
        let area: i32 = (0..REGIONS).map(|r| region(r).2 * region(r).3).sum();
        assert_eq!(area, W * H);
    }
}
