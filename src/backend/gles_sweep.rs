//! Calls every command of OpenGL ES once and looks at what it did.
//!
//! A command works when its effect can be seen: a pixel that it drew, a value
//! that can be read back, or the error that the specification asks for. An
//! address proves nothing, since libglvnd hands out a stub for each command
//! that a driver lacks.
//!
//! The report has to name the right command. So the checks lean on nothing but
//! `ctx.gl`, the commands that every test of this program needs, and a command
//! that can only be seen through another one stays unclear when that one fails.
//! `the_gles_sweep_notices_every_stub` puts this to the test.
//!
//! The sweep has a context of its own. Nothing that it leaves behind changes a
//! measurement.

use super::driver_features;
use super::gles_ffi::{self, *};
use super::gles_shaders as sh;
use super::gles_table::{Commands, GLsync, Nothing, COMMANDS};
use super::sweep::Verdicts;
use crate::api::{ApiInfo, GraphicsApi};
use crate::features::DriverFeatures;
use crate::result::CommandCoverage;
use std::ffi::{c_void, CStr, CString};

mod es2;
mod es3;
mod es31;

/// Calls a command. One that does not exist answers with nothing.
macro_rules! gl {
    ($s:expr, $name:ident($($arg:expr),* $(,)?)) => {
        match $s.c.$name {
            #[allow(clippy::macro_metavars_in_unsafe)]
            Some(f) => unsafe { f($($arg),*) },
            None => Nothing::NOTHING,
        }
    };
}
use gl;

/// Side length of the picture that the checks draw into.
const SIZE: GLsizei = 16;
/// Stands in an output until a command has written there.
const UNSET: GLint = -77_777;

const BLACK: [u8; 4] = [0, 0, 0, 0];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const RED_F: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN_F: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE_F: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

const GL_INVALID_ENUM: GLenum = 0x0500;
const GL_INVALID_VALUE: GLenum = 0x0501;
const GL_INVALID_OPERATION: GLenum = 0x0502;

/// The whole picture as a triangle strip.
const STRIP: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];

const SOLID_VS: &str = "
ATTR vec2 aPos;
uniform float uZ;
void main() { gl_Position = vec4(aPos, uZ, 1.0); }
";
const SOLID_FS: &str = "
uniform vec4 uColor;
void main() { FRAG = uColor; }
";

/// Some checks, and what to call them.
type Part = (&'static str, fn(&mut Sweep));

/// A program that fills with one color.
#[derive(Clone, Copy)]
struct Solid {
    prog: GLuint,
    z: GLint,
    color: GLint,
}

pub(super) struct Sweep<'a> {
    c: Commands,
    ctx: &'a GlContext,
    /// The version of OpenGL ES whose commands are due, times ten.
    es: u8,
    /// The version of desktop OpenGL that stands in for it, times ten.
    desktop: Option<u8>,
    done: Verdicts,
    solid: Solid,
    quad: GLuint,
    fbo: GLuint,
    tex: GLuint,
}

fn error_name(e: GLenum) -> String {
    match e {
        GL_NO_ERROR => "no error".into(),
        GL_INVALID_ENUM => "GL_INVALID_ENUM".into(),
        GL_INVALID_VALUE => "GL_INVALID_VALUE".into(),
        GL_INVALID_OPERATION => "GL_INVALID_OPERATION".into(),
        0x0505 => "GL_OUT_OF_MEMORY".into(),
        0x0506 => "GL_INVALID_FRAMEBUFFER_OPERATION".into(),
        0x0507 => "GL_CONTEXT_LOST".into(),
        e => format!("error 0x{e:x}"),
    }
}

/// Tries all commands of `api` in a context of its own, and asks what the driver offers besides.
pub fn run(api: GraphicsApi, allow_software: bool) -> Result<(ApiInfo, CommandCoverage, DriverFeatures), String> {
    let ctx = gles_ffi::create_context_es31(api, allow_software).map_err(|(en, _)| en)?;
    let features = driver_features::of_gl(&ctx);
    let mut s = Sweep::new(&ctx, api)?;
    s.run();
    Ok((ctx.info.clone(), s.report(), features))
}

impl<'a> Sweep<'a> {
    fn new(ctx: &'a GlContext, api: GraphicsApi) -> Result<Self, String> {
        let gl = &ctx.gl;
        let version = (ctx.gl_version.0 * 10 + ctx.gl_version.1) as u8;
        let desktop = ctx.dialect.is_gl33().then_some(version);
        // A context for ES 2.0 may well be one of ES 3.2. Only what 2.0 has is due.
        let es = match api {
            GraphicsApi::Gles2 => 20,
            _ if desktop.is_some() => 31,
            _ => version.min(31),
        };
        let vs = format!("{}{SOLID_VS}", sh::vs_header(ctx.dialect));
        let fs = format!("{}{SOLID_FS}", sh::fs_header(ctx.dialect));
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos")])?;
        let solid = Solid { prog, z: gl.uloc(prog, c"uZ"), color: gl.uloc(prog, c"uColor") };
        let (mut quad, mut fbo, mut tex) = (0, 0, 0);
        unsafe {
            (gl.gen_buffers)(1, &mut quad);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, quad);
            (gl.buffer_data)(GL_ARRAY_BUFFER, 32, STRIP.as_ptr().cast(), GL_STATIC_DRAW);
            (gl.gen_textures)(1, &mut tex);
            (gl.bind_texture)(GL_TEXTURE_2D, tex);
            let (rgba, byte) = (GL_RGBA, GL_UNSIGNED_BYTE);
            (gl.tex_image_2d)(GL_TEXTURE_2D, 0, rgba as GLint, SIZE, SIZE, 0, rgba, byte, std::ptr::null());
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.bind_texture)(GL_TEXTURE_2D, 0);
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            let status = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            if status != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!("the framebuffer for the command checks is incomplete (0x{status:x})"));
            }
        }
        let c = Commands::load(&*ctx.load);
        Ok(Self { c, ctx, es, desktop, done: Verdicts::default(), solid, quad, fbo, tex })
    }

    fn run(&mut self) {
        let mut parts = es2::PARTS.to_vec();
        if self.es >= 30 {
            parts.extend_from_slice(es3::PARTS);
        }
        if self.es >= 31 {
            parts.extend_from_slice(es31::PARTS);
        }
        for (name, part) in parts {
            // If the driver takes the process down, the last line names the culprit.
            eprintln!("[commands] {name}");
            self.defaults();
            part(self);
            self.quiet();
        }
    }

    fn report(&self) -> CommandCoverage {
        let version = match self.desktop {
            Some(v) => format!("OpenGL {}.{}", v / 10, v % 10),
            None => format!("OpenGL ES {}.{}", self.es / 10, self.es % 10),
        };
        self.done.report(version, COMMANDS.iter().map(|c| c.name).filter(|n| self.due(n)))
    }

    /// Whether the version of this context has the command.
    fn due(&self, name: &str) -> bool {
        COMMANDS
            .iter()
            .any(|c| c.name == name && c.es <= self.es && self.desktop.is_none_or(|v| c.desktop != 0 && c.desktop <= v))
    }

    fn fine(&self, name: &str) -> bool {
        self.done.fine(name)
    }

    fn error(&self) -> GLenum {
        unsafe { (self.ctx.gl.get_error)() }
    }

    /// Forgets the errors that are pending.
    fn quiet(&self) {
        // A lost context never runs out of them.
        (0..16).any(|_| self.error() == GL_NO_ERROR);
    }

    /// Notes what became of a command. An error that is pending counts against it.
    fn judge(&mut self, name: &'static str, works: bool, why: impl FnOnce() -> String) {
        let error = self.error();
        if !self.due(name) {
            return;
        }
        let problem = if !self.c.exists(name) {
            Some("missing".into())
        } else if error != GL_NO_ERROR {
            Some(error_name(error))
        } else {
            (!works).then(why)
        };
        self.done.note(name, problem);
    }

    /// The call before this one was wrong and has to be refused. A stub accepts it.
    fn judge_error(&mut self, name: &'static str, want: &[GLenum]) {
        let got = self.error();
        self.quiet();
        self.judge(name, want.contains(&got), || {
            let want = want.iter().map(|&e| error_name(e)).collect::<Vec<_>>().join(" or ");
            format!("{} for a call that has to raise {want}", error_name(got))
        });
    }

    /// Whether one of the commands `by` does not work. Then nothing can be
    /// said about `names`.
    fn blocked(&mut self, names: &[&'static str], by: &[&'static str]) -> bool {
        let Some(by) = by.iter().find(|n| !self.fine(n)) else { return false };
        self.give_up(names, &format!("needs {by}"));
        true
    }

    /// Something went wrong that `names` have nothing to do with.
    fn give_up(&mut self, names: &[&'static str], why: &str) {
        self.quiet();
        for name in names {
            if self.due(name) {
                self.done.unclear(name, self.c.exists(name), why);
            }
        }
    }

    /// Judges a command that gives two names, and makes better ones if need be.
    fn named(
        &mut self,
        name: &'static str,
        got: [GLuint; 2],
        make: unsafe extern "system" fn(GLsizei, *mut GLuint),
    ) -> [GLuint; 2] {
        let mut names = got;
        let good = got[0] != 0 && got[1] != 0 && got[0] != got[1];
        self.judge(name, good, || format!("names {got:?}"));
        if !good {
            unsafe { make(2, names.as_mut_ptr()) };
        }
        names
    }

    fn ints<const N: usize>(&self, query: GLenum) -> [GLint; N] {
        let mut v = [UNSET; 16];
        unsafe { (self.ctx.gl.get_integerv)(query, v.as_mut_ptr()) };
        std::array::from_fn(|i| v[i])
    }

    fn int(&self, query: GLenum) -> GLint {
        self.ints::<1>(query)[0]
    }

    /// The state that a command has set has to be there.
    fn state(&mut self, name: &'static str, want: &[(GLenum, &[f32])]) {
        let whole = |values: &[f32]| values.iter().all(|v| v.fract() == 0.0);
        if !want.iter().all(|(_, v)| whole(v)) && self.blocked(&[name], &["glGetFloatv"]) {
            return;
        }
        let mut wrong = None;
        for &(query, values) in want {
            let mut got = [UNSET as f32; 16];
            if whole(values) {
                got = self.ints::<16>(query).map(|v| v as f32);
            } else {
                gl!(self, glGetFloatv(query, got.as_mut_ptr()));
            }
            let got = &got[..values.len()];
            if got.iter().zip(values).any(|(a, b)| (a - b).abs() > 1e-6) {
                wrong = wrong.or(Some(format!("state 0x{query:x} is {got:?}, not {values:?}")));
            }
        }
        self.judge(name, wrong.is_none(), || wrong.unwrap());
    }

    /// The state that every part starts from.
    fn defaults(&mut self) {
        let gl = &self.ctx.gl;
        unsafe {
            for cap in [GL_BLEND, GL_DEPTH_TEST, GL_STENCIL_TEST, GL_SCISSOR_TEST, GL_CULL_FACE] {
                (gl.disable)(cap);
            }
            (gl.color_mask)(1, 1, 1, 1);
            (gl.depth_mask)(1);
            (gl.stencil_mask)(!0);
            (gl.pixel_storei)(GL_PACK_ALIGNMENT, 4);
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, 0);
            if let Some(bind) = gl.bind_vertex_array {
                bind(self.ctx.default_vao);
            }
            (gl.use_program)(self.solid.prog);
        }
        self.canvas();
    }

    /// Binds the picture and empties it.
    fn canvas(&self) {
        let gl = &self.ctx.gl;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (gl.viewport)(0, 0, SIZE, SIZE);
        }
        self.clear([0.0; 4]);
    }

    fn clear(&self, color: [f32; 4]) {
        let gl = &self.ctx.gl;
        unsafe {
            (gl.clear_color)(color[0], color[1], color[2], color[3]);
            (gl.clear)(GL_COLOR_BUFFER_BIT);
            (gl.clear_color)(0.0, 0.0, 0.0, 0.0);
        }
    }

    /// A pixel of the framebuffer that is bound for reading.
    fn pixel(&self, x: GLint, y: GLint) -> [u8; 4] {
        let mut p = [77u8; 4];
        unsafe { (self.ctx.gl.read_pixels)(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p.as_mut_ptr().cast()) };
        p
    }

    /// The strip as attribute 0.
    fn bind_quad(&self) {
        let gl = &self.ctx.gl;
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.quad);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
        }
    }

    /// Fills the viewport with the program that is in use.
    fn fill(&self) {
        self.bind_quad();
        unsafe { (self.ctx.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4) };
    }

    /// Gets ready to fill with one color at a depth in [-1, 1].
    fn color(&self, color: [f32; 4], z: f32) {
        let gl = &self.ctx.gl;
        unsafe {
            (gl.use_program)(self.solid.prog);
            (gl.uniform1f)(self.solid.z, z);
            (gl.uniform4fv)(self.solid.color, 1, color.as_ptr());
        }
    }

    fn paint(&self, color: [f32; 4], z: f32) {
        self.color(color, z);
        self.fill();
    }

    /// What a strip looks like that lies in a buffer. It should be green.
    fn strip_in(&self, buffer: GLuint, offset: usize) -> [u8; 4] {
        let gl = &self.ctx.gl;
        self.canvas();
        self.color(GREEN_F, 0.0);
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, buffer);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, offset as *const c_void);
            (gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
        }
        let p = self.pixel(8, 8);
        self.bind_quad();
        p
    }

    /// Compiles with the headers for shaders that any version understands.
    fn program(&self, vs: &str, fs: &str, attribs: &[(u32, &str)]) -> Result<GLuint, String> {
        let vs = format!("{}{vs}", sh::vs_header(self.ctx.dialect));
        let fs = format!("{}{fs}", sh::fs_header(self.ctx.dialect));
        self.ctx.gl.compile_program(&vs, &fs, attribs)
    }

    /// A framebuffer that shows one level of a texture.
    fn show(&self, target: GLenum, tex: GLuint, level: GLint) -> GLuint {
        let gl = &self.ctx.gl;
        let mut fbo = 0;
        unsafe {
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, tex, level);
        }
        fbo
    }

    /// Forgets a framebuffer and goes back to the picture.
    fn hide(&self, fbo: GLuint) {
        unsafe {
            (self.ctx.gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (self.ctx.gl.delete_framebuffers)(1, &fbo);
        }
    }

    /// Two texels of a flat texture.
    fn texels(&self, tex: GLuint, level: GLint, at: [(GLint, GLint); 2]) -> [[u8; 4]; 2] {
        let fbo = self.show(GL_TEXTURE_2D, tex, level);
        let got = at.map(|(x, y)| self.pixel(x, y));
        self.hide(fbo);
        got
    }

    fn make_buffer(&self, target: GLenum, bytes: &[u8]) -> GLuint {
        let gl = &self.ctx.gl;
        let mut b = 0;
        unsafe {
            (gl.gen_buffers)(1, &mut b);
            (gl.bind_buffer)(target, b);
            (gl.buffer_data)(target, bytes.len() as GLsizeiptr, bytes.as_ptr().cast(), GL_DYNAMIC_DRAW);
        }
        b
    }
}

/// The commands of one version whose names start like this.
fn family(es: u8, start: &str) -> Vec<&'static str> {
    COMMANDS.iter().filter(|c| c.es == es && c.name.starts_with(start)).map(|c| c.name).collect()
}

/// `count` pixels of one color.
fn solid_bytes(color: [u8; 4], count: usize) -> Vec<u8> {
    color.iter().copied().cycle().take(count * 4).collect()
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn wrong_pixel(got: [u8; 4], want: [u8; 4]) -> String {
    format!("the picture shows {got:?}, not {want:?}")
}

fn near(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(&a, b)| a.abs_diff(b) <= 3)
}

/// A stub leaves garbage where an address belongs.
fn is_address<T>(p: *const T) -> bool {
    p as usize >= 0x1_0000
}

/// A text that a command points to.
fn string_at(p: *const u8) -> String {
    if !is_address(p) {
        return String::new();
    }
    unsafe { CStr::from_ptr(p.cast()) }.to_string_lossy().into_owned()
}

/// The text in a buffer that a command has filled.
fn text(buffer: &[u8]) -> String {
    let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
    String::from_utf8_lossy(&buffer[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::super::sweep::stubs;
    use super::*;

    const SOURCES: [&str; 3] =
        [include_str!("gles_sweep/es2.rs"), include_str!("gles_sweep/es3.rs"), include_str!("gles_sweep/es31.rs")];

    #[test]
    fn the_table_has_every_command_of_es_3_1() {
        let count = |es| COMMANDS.iter().filter(|c| c.es == es).count();
        assert_eq!((count(20), count(30), count(31)), (142, 104, 68));
        let mut names: Vec<_> = COMMANDS.iter().map(|c| c.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 314);
    }

    #[test]
    fn every_command_is_called() {
        let source = SOURCES.concat();
        let words: std::collections::HashSet<&str> =
            source.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').collect();
        let forgotten: Vec<_> = COMMANDS.iter().map(|c| c.name).filter(|n| !words.contains(n)).collect();
        assert!(forgotten.is_empty(), "never tried: {forgotten:?}");
    }

    /// `cargo test -- --ignored --nocapture sweep_the_gles_driver` tries the
    /// driver of this computer, also a software one.
    #[test]
    #[ignore = "needs a driver"]
    #[cfg(target_os = "linux")]
    fn sweep_the_gles_driver() {
        let api = std::env::var("SWEEP_API").ok().and_then(|v| GraphicsApi::from_key(&v));
        for api in api.map_or(vec![GraphicsApi::Gles2, GraphicsApi::Gles3], |api| vec![api]) {
            let ctx = gles_ffi::create_context_es31(api, true).unwrap();
            let mut s = Sweep::new(&ctx, api).unwrap();
            s.c = Commands::load(&|name| stubs::swap(name, (ctx.load)(name)));
            s.run();
            stubs::show(&s.report());
        }
    }

    #[test]
    #[ignore = "needs a driver"]
    #[cfg(target_os = "linux")]
    fn the_gles_sweep_notices_every_stub() {
        // Nothing tells these from a stub: there is no error to provoke and no
        // promise about what has happened when they return.
        let silent = |api, name| {
            ["glFlush", "glMemoryBarrier", "glReleaseShaderCompiler"].contains(&name)
                || name == "glFinish" && api == "gles2"
        };
        let mut jobs = Vec::new();
        for stub in ["garbage", "zero", "null"] {
            for (api, es) in [("gles2", 20), ("gles3", 31)] {
                jobs.extend(COMMANDS.iter().filter(|c| c.es <= es).map(|c| {
                    let silent = stub != "null" && silent(api, c.name);
                    stubs::Job { api, stub, victim: c.name, silent }
                }));
            }
        }
        stubs::notices_all("sweep_the_gles_driver", &jobs);
    }
}
