//! The few OpenGL calls rlgl does not wrap, and shaders for every dialect.
//!
//! Gizlet OS runs OpenGL ES 3.0 (`#version 300 es`), desktops OpenGL 3.3
//! (`#version 330`) and browsers WebGL 1 (`#version 100`). Shader bodies use
//! `ATTR`, `VARY`, `TEX` and `FRAG`, which each header defines.

#![allow(dead_code)]

use raylib_sys as ffi;
use std::ffi::{CStr, CString};

pub const VENDOR: u32 = 0x1F00;
pub const RENDERER: u32 = 0x1F01;
pub const VERSION: u32 = 0x1F02;
pub const SHADING_LANGUAGE_VERSION: u32 = 0x8B8C;
const RGBA: u32 = 0x1908;
const UNSIGNED_BYTE: u32 = 0x1401;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Gl33,
    Es3,
    Es2,
}

pub fn dialect() -> Dialect {
    let v = unsafe { ffi::rlGetVersion() };
    if v == ffi::rlGlVersion::RL_OPENGL_ES_20 as i32 {
        Dialect::Es2
    } else if v == ffi::rlGlVersion::RL_OPENGL_ES_30 as i32 {
        Dialect::Es3
    } else {
        Dialect::Gl33
    }
}

#[cfg(all(target_os = "linux", feature = "gizlet-os"))]
mod imp {
    //! Runtime 1's raylib loads libGLESv2; take its entry points from there,
    //! since the device libraries are not available when linking.
    use std::ffi::c_void;
    use std::sync::OnceLock;

    struct Api {
        finish: unsafe extern "C" fn(),
        read_pixels: unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, *mut c_void),
        get_string: unsafe extern "C" fn(u32) -> *const u8,
    }

    fn api() -> Option<&'static Api> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let handle = [c"libGLESv2.so.2", c"libGLESv2.so"]
                .iter()
                .map(|name| libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL))
                .find(|h| !h.is_null())?;
            let sym = |name: &std::ffi::CStr| {
                let p = libc::dlsym(handle, name.as_ptr());
                (!p.is_null()).then_some(p)
            };
            Some(Api {
                finish: std::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(sym(c"glFinish")?),
                read_pixels: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, *mut c_void),
                >(sym(c"glReadPixels")?),
                get_string: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32) -> *const u8>(sym(
                    c"glGetString",
                )?),
            })
        })
        .as_ref()
    }

    pub unsafe fn finish() {
        if let Some(a) = api() {
            (a.finish)()
        }
    }
    pub unsafe fn read_pixels(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, data: *mut c_void) {
        if let Some(a) = api() {
            (a.read_pixels)(x, y, w, h, format, ty, data)
        }
    }
    pub unsafe fn get_string(name: u32) -> *const u8 {
        api().map_or(std::ptr::null(), |a| (a.get_string)(name))
    }
}

#[cfg(not(all(target_os = "linux", feature = "gizlet-os")))]
mod imp {
    //! raylib already links the platform's OpenGL library (the OpenGL
    //! framework, opengl32 or Emscripten's WebGL bindings).
    use std::ffi::c_void;

    #[cfg_attr(windows, link(name = "opengl32"))]
    #[cfg_attr(all(target_os = "linux", not(feature = "gizlet-os")), link(name = "GL"))]
    unsafe extern "system" {
        #[link_name = "glFinish"]
        fn gl_finish();
        #[link_name = "glReadPixels"]
        fn gl_read_pixels(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, data: *mut c_void);
        #[link_name = "glGetString"]
        fn gl_get_string(name: u32) -> *const u8;
    }

    pub unsafe fn finish() {
        gl_finish()
    }
    pub unsafe fn read_pixels(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, data: *mut c_void) {
        gl_read_pixels(x, y, w, h, format, ty, data)
    }
    pub unsafe fn get_string(name: u32) -> *const u8 {
        gl_get_string(name)
    }
}

/// Waits until the GPU has finished everything submitted so far.
pub fn finish() {
    unsafe { imp::finish() }
}

/// Reads `w × h` RGBA pixels of the bound framebuffer, bottom row first.
/// Reading also waits for the rendering into it to finish, which is the only
/// reliable wait in a browser.
pub fn read_rgba(x: i32, y: i32, w: i32, h: i32) -> Vec<u8> {
    let mut out = vec![0u8; (w.max(0) * h.max(0) * 4) as usize];
    if !out.is_empty() {
        unsafe { imp::read_pixels(x, y, w, h, RGBA, UNSIGNED_BYTE, out.as_mut_ptr().cast()) };
    }
    out
}

pub fn string(name: u32) -> String {
    let p = unsafe { imp::get_string(name) };
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p.cast()) }.to_string_lossy().trim().to_string()
}

fn vertex_header(d: Dialect) -> &'static str {
    match d {
        Dialect::Gl33 => "#version 330\n#define ATTR in\n#define VARY out\n",
        Dialect::Es3 => "#version 300 es\nprecision highp float;\n#define ATTR in\n#define VARY out\n",
        Dialect::Es2 => "#version 100\nprecision highp float;\n#define ATTR attribute\n#define VARY varying\n",
    }
}

fn fragment_header(d: Dialect) -> &'static str {
    match d {
        Dialect::Gl33 => "#version 330\n#define VARY in\n#define TEX texture\nout vec4 fragOut;\n#define FRAG fragOut\n",
        Dialect::Es3 => {
            "#version 300 es\nprecision highp float;\n#define VARY in\n#define TEX texture\nout vec4 fragOut;\n#define FRAG fragOut\n"
        }
        Dialect::Es2 => {
            "#version 100\n#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n#define VARY varying\n#define TEX texture2D\n#define FRAG gl_FragColor\n"
        }
    }
}

/// A compiled program and the locations it asked for.
pub struct Program {
    pub id: u32,
}

impl Program {
    /// Compiles `vs` and `fs` bodies for the running dialect, or `None` when
    /// the driver rejects them.
    pub fn new(vs: &str, fs: &str) -> Option<Program> {
        let d = dialect();
        let vs = CString::new(format!("{}{vs}", vertex_header(d))).ok()?;
        let fs = CString::new(format!("{}{fs}", fragment_header(d))).ok()?;
        let shader = unsafe { ffi::LoadShaderFromMemory(vs.as_ptr(), fs.as_ptr()) };
        let default = unsafe { ffi::rlGetShaderIdDefault() };
        if shader.id == 0 || shader.id == default {
            return None;
        }
        // raylib keeps a location table we do not use.
        unsafe { ffi::MemFree(shader.locs.cast()) };
        Some(Program { id: shader.id })
    }

    pub fn uniform(&self, name: &CStr) -> i32 {
        unsafe { ffi::rlGetLocationUniform(self.id, name.as_ptr()) }
    }

    pub fn attrib(&self, name: &CStr) -> i32 {
        unsafe { ffi::rlGetLocationAttrib(self.id, name.as_ptr()) }
    }

    pub fn bind(&self) {
        unsafe { ffi::rlEnableShader(self.id) };
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        unsafe { ffi::rlUnloadShaderProgram(self.id) };
    }
}

pub fn set_vec4(loc: i32, v: [f32; 4]) {
    if loc >= 0 {
        unsafe {
            ffi::rlSetUniform(loc, v.as_ptr().cast(), ffi::rlShaderUniformDataType::RL_SHADER_UNIFORM_VEC4 as i32, 1)
        };
    }
}

pub fn set_int(loc: i32, v: i32) {
    if loc >= 0 {
        unsafe {
            ffi::rlSetUniform(
                loc,
                (&v as *const i32).cast(),
                ffi::rlShaderUniformDataType::RL_SHADER_UNIFORM_INT as i32,
                1,
            )
        };
    }
}

pub fn set_matrix(loc: i32, m: ffi::Matrix) {
    if loc >= 0 {
        unsafe { ffi::rlSetUniformMatrix(loc, m) };
    }
}

/// Binds `texture` to unit `slot`.
pub fn bind_texture(slot: i32, texture: u32) {
    unsafe {
        ffi::rlActiveTextureSlot(slot);
        ffi::rlEnableTexture(texture);
    }
}

pub fn unbind_textures(slots: i32) {
    unsafe {
        for slot in (0..slots).rev() {
            ffi::rlActiveTextureSlot(slot);
            ffi::rlDisableTexture();
        }
    }
}

/// Software rasterizers that run on the CPU.
pub fn is_software(renderer: &str) -> bool {
    let r = renderer.to_lowercase();
    ["llvmpipe", "softpipe", "swiftshader", "software", "lavapipe", "swrast"].iter().any(|s| r.contains(s))
}
