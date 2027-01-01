//! Uses every extension of OpenGL ES and EGL that a driver offers, and looks
//! at what it did.
//!
//! The list that a driver gives is only a promise. Here each extension has to
//! show something that OpenGL ES without it does not have: a pixel, a number,
//! a name that can be read back. Each check gets a context of its own, so
//! nothing that one leaves behind changes the next one.
//!
//! Only EGL gives a real context of OpenGL ES. On macOS, Windows and in the
//! browser something else stands in for it, whose extensions have other names.

use super::extensions::{unknown, wanted, Event, Outcome};
use super::gles_ffi::{self, *};
use crate::api::GraphicsApi;
use std::ffi::{c_char, c_void, CString};

mod draws;
mod egl;
mod shaders;
mod targets;
mod textures;

/// An extension, the first version of OpenGL ES that it needs, times ten, and
/// how to see it at work.
type Check = (&'static str, u8, fn(&Rig) -> Outcome);

/// The address of a command of the extension. The letters of the extension's
/// author go behind the name.
macro_rules! cmd {
    ($r:expr, $name:literal, ($($arg:ty),* $(,)?) $(-> $ret:ty)?) => {
        unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "system" fn($($arg),*) $(-> $ret)?>(
                $r.address($name, true)?,
            )
        }
    };
}
use cmd;

/// The same for a command of OpenGL ES itself.
macro_rules! core {
    ($r:expr, $name:literal, ($($arg:ty),* $(,)?) $(-> $ret:ty)?) => {
        unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "system" fn($($arg),*) $(-> $ret)?>(
                $r.address($name, false)?,
            )
        }
    };
}
use core;

/// Side length of the picture that the checks draw into.
const SIZE: GLsizei = 16;

const BLACK: [u8; 4] = [0, 0, 0, 0];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const RED_F: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN_F: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE_F: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHITE_F: [f32; 4] = [1.0; 4];

/// The whole picture as a triangle strip.
const STRIP: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];

fn checks() -> impl Iterator<Item = &'static Check> {
    let all = [textures::CHECKS, targets::CHECKS, draws::CHECKS, shaders::CHECKS, egl::CHECKS];
    all.into_iter().flatten().filter(|c| wanted(c.0))
}

/// Tries the extensions that the driver offers, except the first `skip` of them.
pub fn run(api: GraphicsApi, allow_software: bool, skip: usize, tell: &mut dyn FnMut(Event)) -> Result<(), String> {
    let mut ctx = gles_ffi::create_context_es31(api, allow_software).map_err(|(en, _)| en)?;
    tell(Event::Info(ctx.info.clone()));
    // A context for ES 2.0 may well be one of ES 3.2. Only what 2.0 allows is due.
    let es = match api {
        GraphicsApi::Gles2 => 20,
        _ => (ctx.gl_version.0 * 10 + ctx.gl_version.1) as u8,
    };
    let offers =
        |name: &str| has_extension_token(&ctx.extensions, name) || has_extension_token(&ctx.egl_extensions, name);
    let (due, absent): (Vec<&Check>, Vec<&Check>) =
        checks().filter(|c| c.1 <= es || api == GraphicsApi::Gles3).partition(|c| c.1 <= es && offers(c.0));
    tell(Event::Plan(due.len(), absent.iter().map(|c| c.0.to_string()).collect()));
    for &&(name, _, check) in due.iter().skip(skip) {
        tell(Event::Start(name.into()));
        let outcome = ctx.renew().and_then(|()| {
            let rig = Rig::new(&ctx, name, es)?;
            let outcome = check(&rig);
            match rig.error() {
                GL_NO_ERROR => outcome,
                error => Err(outcome.err().map_or(String::new(), |why| why + ", and ") + &error_name(error)),
            }
        });
        tell(Event::Done(name.into(), outcome.err()));
    }
    Ok(())
}

fn error_name(e: GLenum) -> String {
    match e {
        0x0500 => "GL_INVALID_ENUM".into(),
        0x0501 => "GL_INVALID_VALUE".into(),
        0x0502 => "GL_INVALID_OPERATION".into(),
        0x0505 => "GL_OUT_OF_MEMORY".into(),
        0x0506 => "GL_INVALID_FRAMEBUFFER_OPERATION".into(),
        0x0507 => "GL_CONTEXT_LOST".into(),
        e => format!("error 0x{e:x}"),
    }
}

/// What a check has to work with.
struct Rig<'a> {
    ctx: &'a GlContext,
    gl: &'a GlFns,
    /// The extension that is being tried.
    name: &'static str,
    /// The version of OpenGL ES, times ten.
    es: u8,
    quad: GLuint,
    /// The picture, and the texture that it lies in.
    fbo: GLuint,
    tex: GLuint,
}

impl<'a> Rig<'a> {
    fn new(ctx: &'a GlContext, name: &'static str, es: u8) -> Result<Self, String> {
        let gl = &ctx.gl;
        let mut rig = Self { ctx, gl, name, es, quad: 0, fbo: 0, tex: 0 };
        rig.quad = rig.buffer(GL_ARRAY_BUFFER, &STRIP);
        rig.tex = rig.texture::<u8>(SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, &[]);
        rig.fbo = rig.framebuffer(rig.tex);
        rig.complete()?;
        rig.canvas();
        Ok(rig)
    }

    /// The address of a command, with the letters of the extension's author or as it is.
    fn address(&self, name: &str, extension: bool) -> Result<*const c_void, String> {
        let author = self.name.split('_').nth(1).filter(|_| extension).unwrap_or_default();
        let name = CString::new(format!("{name}{author}")).unwrap();
        let p = (self.ctx.load)(&name);
        if p.is_null() {
            Err(format!("{} is missing", name.to_string_lossy()))
        } else {
            Ok(p)
        }
    }

    fn offers(&self, name: &str) -> bool {
        has_extension_token(&self.ctx.extensions, name) || has_extension_token(&self.ctx.egl_extensions, name)
    }

    fn int(&self, what: GLenum) -> GLint {
        let mut v = [-77_777; 4];
        unsafe { (self.gl.get_integerv)(what, v.as_mut_ptr()) };
        v[0]
    }

    /// The error that is pending, which is forgotten.
    fn error(&self) -> GLenum {
        unsafe { (self.gl.get_error)() }
    }

    // ---- Pictures ----

    /// Binds the picture and empties it.
    fn canvas(&self) {
        unsafe {
            (self.gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (self.gl.viewport)(0, 0, SIZE, SIZE);
        }
        self.clear([0.0; 4]);
    }

    fn clear(&self, [r, g, b, a]: [f32; 4]) {
        unsafe {
            (self.gl.clear_color)(r, g, b, a);
            (self.gl.clear)(GL_COLOR_BUFFER_BIT);
        }
    }

    /// A pixel of the framebuffer that is bound.
    fn pixel(&self, x: GLint, y: GLint) -> [u8; 4] {
        let mut p = [77u8; 4];
        unsafe { (self.gl.read_pixels)(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p.as_mut_ptr().cast()) };
        p
    }

    /// Fills the viewport with the program that is in use.
    fn fill(&self) {
        unsafe {
            (self.gl.bind_buffer)(GL_ARRAY_BUFFER, self.quad);
            (self.gl.enable_vertex_attrib_array)(0);
            (self.gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (self.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
        }
    }

    fn draw(&self, prog: GLuint) {
        unsafe { (self.gl.use_program)(prog) };
        self.fill();
    }

    /// The middle of an empty picture after a program has filled it.
    fn shown(&self, prog: GLuint) -> [u8; 4] {
        self.canvas();
        self.draw(prog);
        self.pixel(8, 8)
    }

    /// Fills the viewport with a color at a depth between -1 and 1.
    fn paint(&self, color: [f32; 4], z: f32) -> Outcome {
        let prog = self.program(
            "#version 100\nattribute vec2 aPos; uniform float z; void main() { gl_Position = vec4(aPos, z, 1.0); }",
            "#version 100\nprecision highp float; uniform vec4 c; void main() { gl_FragColor = c; }",
        )?;
        unsafe {
            (self.gl.use_program)(prog);
            (self.gl.uniform1f)(self.gl.uloc(prog, c"z"), z);
            (self.gl.uniform4fv)(self.gl.uloc(prog, c"c"), 1, color.as_ptr());
        }
        self.fill();
        Ok(())
    }

    // ---- Programs ----

    /// A program whose first attribute is `aPos`.
    fn program(&self, vs: &str, fs: &str) -> Result<GLuint, String> {
        self.gl.compile_program(vs, fs, &[(0, "aPos"), (1, "aMore")])
    }

    /// Switches the extension on in a shader.
    fn on(&self) -> String {
        format!("#extension {} : require\n", self.name)
    }

    /// A program that fills the picture. The fragment shader of this version
    /// of GLSL writes `color` and knows its place as `uv`, from 0 to 1.
    fn filling(&self, version: u32, extensions: &str, declare: &str, body: &str) -> Result<GLuint, String> {
        let old = version == 100;
        let es = if old { "" } else { " es" };
        let (attribute, varying) = if old { ("attribute", "varying") } else { ("in", "out") };
        let vs = format!(
            "#version {version}{es}\n{attribute} vec2 aPos; {varying} highp vec2 uv;
void main() {{ uv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }}"
        );
        let output = if old {
            "varying highp vec2 uv;\n#define color gl_FragColor"
        } else {
            "precision highp int; in highp vec2 uv; layout(location = 0) out highp vec4 color;"
        };
        let fs = format!(
            "#version {version}{es}\n{extensions}precision highp float; {output}\n{declare}\nvoid main() {{ {body} }}"
        );
        self.program(&vs, &fs)
    }

    /// A program that is green where the condition holds, and red elsewhere.
    fn proof(&self, version: u32, declare: &str, before: &str, condition: &str) -> Outcome {
        let body = format!("{before} color = ({condition}) ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);");
        same(self.shown(self.filling(version, &self.on(), declare, &body)?), GREEN)
    }

    // ---- Textures ----

    /// A texture without filtering and without repetition. No data leaves it empty.
    fn texture<T: Copy>(&self, w: GLsizei, h: GLsizei, format: GLenum, kind: GLenum, data: &[T]) -> GLuint {
        self.sized(w, h, format, format, kind, data)
    }

    /// The same with an internal format of its own.
    fn sized<T: Copy>(&self, w: i32, h: i32, internal: GLenum, format: GLenum, kind: GLenum, data: &[T]) -> GLuint {
        let t = self.bare(GL_TEXTURE_2D);
        let data = if data.is_empty() { std::ptr::null() } else { data.as_ptr().cast() };
        unsafe { (self.gl.tex_image_2d)(GL_TEXTURE_2D, 0, internal as GLint, w, h, 0, format, kind, data) };
        t
    }

    /// A texture that has no image yet. It stays bound.
    fn bare(&self, target: GLenum) -> GLuint {
        let mut t = 0;
        unsafe {
            (self.gl.gen_textures)(1, &mut t);
            (self.gl.bind_texture)(target, t);
        }
        for (what, value) in [
            (GL_TEXTURE_MIN_FILTER, GL_NEAREST),
            (GL_TEXTURE_MAG_FILTER, GL_NEAREST),
            (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
            (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
        ] {
            self.parameter(target, what, value);
        }
        t
    }

    fn parameter(&self, target: GLenum, what: GLenum, value: GLenum) {
        unsafe { (self.gl.tex_parameteri)(target, what, value as GLint) };
    }

    /// The texture that is bound, seen through a shader at one place.
    fn texel(&self, x: f32, y: f32) -> Result<[u8; 4], String> {
        let body = format!("color = texture2D(s, vec2({x:?}, {y:?}));");
        Ok(self.shown(self.filling(100, "", "uniform highp sampler2D s;", &body)?))
    }

    /// The texture that is bound has these values at one place, more exactly than a pixel can show.
    fn holds(&self, x: f32, y: f32, want: [f32; 4], tolerance: f32) -> Outcome {
        let [r, g, b, a] = want;
        let body = format!(
            "vec4 d = abs(texture2D(s, vec2({x:?}, {y:?})) - vec4({r:?}, {g:?}, {b:?}, {a:?}));
color = max(max(d.r, d.g), max(d.b, d.a)) <= {tolerance:?} ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);"
        );
        let got = self.shown(self.filling(100, "", "uniform highp sampler2D s;", &body)?);
        same(got, GREEN).map_err(|_| format!("the texel is not {want:?}"))
    }

    // ---- Framebuffers and buffers ----

    /// A framebuffer that draws into a texture. It stays bound.
    fn framebuffer(&self, tex: GLuint) -> GLuint {
        let mut fbo = 0;
        unsafe {
            (self.gl.gen_framebuffers)(1, &mut fbo);
            (self.gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (self.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            (self.gl.viewport)(0, 0, SIZE, SIZE);
        }
        fbo
    }

    fn complete(&self) -> Outcome {
        match unsafe { (self.gl.check_framebuffer_status)(GL_FRAMEBUFFER) } {
            GL_FRAMEBUFFER_COMPLETE => Ok(()),
            status => Err(format!("the framebuffer is incomplete (0x{status:x})")),
        }
    }

    /// Gives the framebuffer that is bound a renderbuffer of the size of the picture.
    fn renderbuffer(&self, place: GLenum, format: GLenum) -> GLuint {
        let mut rb = 0;
        unsafe {
            (self.gl.gen_renderbuffers)(1, &mut rb);
            (self.gl.bind_renderbuffer)(GL_RENDERBUFFER, rb);
            (self.gl.renderbuffer_storage)(GL_RENDERBUFFER, format, SIZE, SIZE);
            (self.gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, place, GL_RENDERBUFFER, rb);
        }
        rb
    }

    /// A buffer with these contents. It stays bound.
    fn buffer<T: Copy>(&self, target: GLenum, data: &[T]) -> GLuint {
        let mut b = 0;
        unsafe {
            (self.gl.gen_buffers)(1, &mut b);
            (self.gl.bind_buffer)(target, b);
            (self.gl.buffer_data)(target, size_of_val(data) as GLsizeiptr, data.as_ptr().cast(), GL_DYNAMIC_DRAW);
        }
        b
    }
}

// ---- What the checks compare ----

fn same(got: [u8; 4], want: [u8; 4]) -> Outcome {
    close(got, want, 3)
}

fn close(got: [u8; 4], want: [u8; 4], tolerance: u8) -> Outcome {
    let near = got.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= tolerance);
    near.then_some(()).ok_or_else(|| format!("the picture shows {got:?}, not {want:?}"))
}

/// Anything else that has to be true.
fn so(right: bool, why: impl FnOnce() -> String) -> Outcome {
    right.then_some(()).ok_or_else(why)
}

/// A text in a buffer that a command has filled.
fn text(buffer: &[u8]) -> String {
    let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
    String::from_utf8_lossy(&buffer[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_extension_is_there_once() {
        let mut names: Vec<_> = checks().map(|c| c.0).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count);
        assert!(checks().all(|c| [20, 30, 31, 32].contains(&c.1)));
    }
}
