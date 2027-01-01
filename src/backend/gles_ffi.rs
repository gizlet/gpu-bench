//! Dynamic headless OpenGL ES 2.0 / 3.0 (Linux EGL surfaceless / GBM render node)
//! and hidden desktop OpenGL 3.3 Core (macOS / Windows) context & function loader.
//! Zero compile-time EGL or GLES linking; gracefully reports UNAVAILABLE on failure.

#![allow(dead_code, non_camel_case_types, clippy::too_many_arguments, clippy::missing_transmute_annotations)]

use crate::api::{is_software_renderer, ApiAvailability, ApiInfo, GraphicsApi};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

pub type GLenum = c_uint;
pub type GLboolean = u8;
pub type GLbitfield = c_uint;
pub type GLint = c_int;
pub type GLsizei = c_int;
pub type GLuint = c_uint;
pub type GLfloat = f32;
pub type GLsizeiptr = isize;
pub type GLintptr = isize;
/// Asks the driver for the address of a command.
pub type GetProc = Box<dyn Fn(&CStr) -> *const c_void>;

// Core GL / GLES constants
pub const GL_NO_ERROR: GLenum = 0;
pub const GL_FALSE: GLboolean = 0;
pub const GL_TRUE: GLboolean = 1;
pub const GL_ZERO: GLenum = 0;
pub const GL_ONE: GLenum = 1;
pub const GL_TRIANGLES: GLenum = 0x0004;
pub const GL_TRIANGLE_STRIP: GLenum = 0x0005;
pub const GL_TRIANGLE_FAN: GLenum = 0x0006;
pub const GL_SRC_COLOR: GLenum = 0x0300;
pub const GL_ONE_MINUS_SRC_COLOR: GLenum = 0x0301;
pub const GL_SRC_ALPHA: GLenum = 0x0302;
pub const GL_ONE_MINUS_SRC_ALPHA: GLenum = 0x0303;
pub const GL_DST_ALPHA: GLenum = 0x0304;
pub const GL_ONE_MINUS_DST_ALPHA: GLenum = 0x0305;
pub const GL_DST_COLOR: GLenum = 0x0306;
pub const GL_ONE_MINUS_DST_COLOR: GLenum = 0x0307;
pub const GL_CONSTANT_COLOR: GLenum = 0x8001;
pub const GL_ONE_MINUS_CONSTANT_COLOR: GLenum = 0x8002;
pub const GL_CONSTANT_ALPHA: GLenum = 0x8003;
pub const GL_ONE_MINUS_CONSTANT_ALPHA: GLenum = 0x8004;
pub const GL_SRC1_COLOR_EXT: GLenum = 0x88F9;
pub const GL_ONE_MINUS_SRC1_COLOR_EXT: GLenum = 0x88FA;
pub const GL_SRC1_ALPHA_EXT: GLenum = 0x8589;
pub const GL_ONE_MINUS_SRC1_ALPHA_EXT: GLenum = 0x88FB;
pub const GL_NEVER: GLenum = 0x0200;
pub const GL_LESS: GLenum = 0x0201;
pub const GL_EQUAL: GLenum = 0x0202;
pub const GL_LEQUAL: GLenum = 0x0203;
pub const GL_GREATER: GLenum = 0x0204;
pub const GL_NOTEQUAL: GLenum = 0x0205;
pub const GL_GEQUAL: GLenum = 0x0206;
pub const GL_ALWAYS: GLenum = 0x0207;
pub const GL_FRONT: GLenum = 0x0404;
pub const GL_BACK: GLenum = 0x0405;
pub const GL_FRONT_AND_BACK: GLenum = 0x0408;
pub const GL_CW: GLenum = 0x0900;
pub const GL_CCW: GLenum = 0x0901;
pub const GL_CULL_FACE: GLenum = 0x0B44;
pub const GL_DEPTH_TEST: GLenum = 0x0B71;
pub const GL_STENCIL_TEST: GLenum = 0x0B90;
pub const GL_BLEND: GLenum = 0x0BE2;
pub const GL_SCISSOR_TEST: GLenum = 0x0C11;
pub const GL_UNPACK_ALIGNMENT: GLenum = 0x0CF5;
pub const GL_PACK_ALIGNMENT: GLenum = 0x0D05;
pub const GL_TEXTURE_2D: GLenum = 0x0DE1;
pub const GL_TEXTURE_2D_ARRAY: GLenum = 0x8C1A;
pub const GL_TEXTURE_CUBE_MAP: GLenum = 0x8513;
pub const GL_TEXTURE_CUBE_MAP_POSITIVE_X: GLenum = 0x8515;
pub const GL_BYTE: GLenum = 0x1400;
pub const GL_UNSIGNED_BYTE: GLenum = 0x1401;
pub const GL_SHORT: GLenum = 0x1402;
pub const GL_UNSIGNED_SHORT: GLenum = 0x1403;
pub const GL_UNSIGNED_SHORT_4_4_4_4: GLenum = 0x8033;
pub const GL_UNSIGNED_SHORT_5_5_5_1: GLenum = 0x8034;
pub const GL_UNSIGNED_SHORT_5_6_5: GLenum = 0x8363;
pub const GL_RGBA4: GLenum = 0x8056;
pub const GL_RGB565: GLenum = 0x8D62;
pub const GL_INT: GLenum = 0x1404;
pub const GL_UNSIGNED_INT: GLenum = 0x1405;
pub const GL_FLOAT: GLenum = 0x1406;
pub const GL_HALF_FLOAT: GLenum = 0x140B;
pub const GL_KEEP: GLenum = 0x1E00;
pub const GL_REPLACE: GLenum = 0x1E01;
pub const GL_INCR: GLenum = 0x1E02;
pub const GL_DECR: GLenum = 0x1E03;
pub const GL_INVERT: GLenum = 0x150A;
pub const GL_RED: GLenum = 0x1903;
pub const GL_GREEN: GLenum = 0x1904;
pub const GL_BLUE: GLenum = 0x1905;
pub const GL_ALPHA: GLenum = 0x1906;
pub const GL_RGB: GLenum = 0x1907;
pub const GL_RGBA: GLenum = 0x1908;
pub const GL_RG: GLenum = 0x8227;
pub const GL_R8: GLenum = 0x8229;
pub const GL_RG8: GLenum = 0x822B;
pub const GL_RG16F: GLenum = 0x822F;
pub const GL_RGBA8: GLenum = 0x8058;
pub const GL_SRGB8_ALPHA8: GLenum = 0x8C43;
pub const GL_RGBA16F: GLenum = 0x881A;
pub const GL_FRAMEBUFFER_SRGB: GLenum = 0x8DB9;
pub const GL_VENDOR: GLenum = 0x1F00;
pub const GL_RENDERER: GLenum = 0x1F01;
pub const GL_VERSION: GLenum = 0x1F02;
pub const GL_EXTENSIONS: GLenum = 0x1F03;
pub const GL_SHADING_LANGUAGE_VERSION: GLenum = 0x8B8C;
pub const GL_NEAREST: GLenum = 0x2600;
pub const GL_LINEAR: GLenum = 0x2601;
pub const GL_NEAREST_MIPMAP_NEAREST: GLenum = 0x2700;
pub const GL_LINEAR_MIPMAP_NEAREST: GLenum = 0x2701;
pub const GL_NEAREST_MIPMAP_LINEAR: GLenum = 0x2702;
pub const GL_LINEAR_MIPMAP_LINEAR: GLenum = 0x2703;
pub const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
pub const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
pub const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
pub const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
pub const GL_TEXTURE_BASE_LEVEL: GLenum = 0x813C;
pub const GL_TEXTURE_MAX_LEVEL: GLenum = 0x813D;
pub const GL_TEXTURE_SWIZZLE_R: GLenum = 0x8E42;
pub const GL_TEXTURE_SWIZZLE_G: GLenum = 0x8E43;
pub const GL_TEXTURE_SWIZZLE_B: GLenum = 0x8E44;
pub const GL_TEXTURE_SWIZZLE_A: GLenum = 0x8E45;
pub const GL_REPEAT: GLenum = 0x2901;
pub const GL_CLAMP_TO_EDGE: GLenum = 0x812F;
pub const GL_MIRRORED_REPEAT: GLenum = 0x8370;
pub const GL_FUNC_ADD: GLenum = 0x8006;
pub const GL_MIN: GLenum = 0x8007;
pub const GL_MAX: GLenum = 0x8008;
pub const GL_FUNC_SUBTRACT: GLenum = 0x800A;
pub const GL_FUNC_REVERSE_SUBTRACT: GLenum = 0x800B;
pub const GL_TEXTURE0: GLenum = 0x84C0;
pub const GL_ARRAY_BUFFER: GLenum = 0x8892;
pub const GL_ELEMENT_ARRAY_BUFFER: GLenum = 0x8893;
pub const GL_UNIFORM_BUFFER: GLenum = 0x8A11;
pub const GL_STREAM_DRAW: GLenum = 0x88E0;
pub const GL_STATIC_DRAW: GLenum = 0x88E4;
pub const GL_DYNAMIC_DRAW: GLenum = 0x88E8;
pub const GL_MAP_WRITE_BIT: GLbitfield = 0x0002;
pub const GL_MAP_INVALIDATE_BUFFER_BIT: GLbitfield = 0x0008;
pub const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
pub const GL_VERTEX_SHADER: GLenum = 0x8B31;
pub const GL_COMPILE_STATUS: GLenum = 0x8B81;
pub const GL_LINK_STATUS: GLenum = 0x8B82;
pub const GL_INFO_LOG_LENGTH: GLenum = 0x8B84;
pub const GL_FRAMEBUFFER: GLenum = 0x8D40;
pub const GL_READ_FRAMEBUFFER: GLenum = 0x8CA8;
pub const GL_DRAW_FRAMEBUFFER: GLenum = 0x8CA9;
pub const GL_RENDERBUFFER: GLenum = 0x8D41;
pub const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
pub const GL_DEPTH_ATTACHMENT: GLenum = 0x8D00;
pub const GL_STENCIL_ATTACHMENT: GLenum = 0x8D20;
pub const GL_DEPTH_STENCIL_ATTACHMENT: GLenum = 0x821A;
pub const GL_DEPTH_STENCIL: GLenum = 0x84F9;
pub const GL_DEPTH24_STENCIL8: GLenum = 0x88F0;
pub const GL_DEPTH_COMPONENT16: GLenum = 0x81A5;
pub const GL_STENCIL_INDEX8: GLenum = 0x8D48;
pub const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;
pub const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;
pub const GL_DEPTH_BUFFER_BIT: GLbitfield = 0x0000_0100;
pub const GL_STENCIL_BUFFER_BIT: GLbitfield = 0x0000_0400;
pub const GL_PRIMITIVE_RESTART: GLenum = 0x8F9D;
pub const GL_PRIMITIVE_RESTART_FIXED_INDEX: GLenum = 0x8D69;
pub const GL_MAJOR_VERSION: GLenum = 0x821B;
pub const GL_NUM_EXTENSIONS: GLenum = 0x821D;
pub const GL_INVALID_INDEX: GLuint = 0xFFFF_FFFF;
// G12 (MSAA, compressed, 3D/array/shadow, compute) constants
pub const GL_NONE: GLenum = 0;
pub const GL_TEXTURE_3D: GLenum = 0x806F;
pub const GL_TEXTURE_WRAP_R: GLenum = 0x8072;
pub const GL_TEXTURE_COMPARE_MODE: GLenum = 0x884C;
pub const GL_TEXTURE_COMPARE_FUNC: GLenum = 0x884D;
pub const GL_COMPARE_REF_TO_TEXTURE: GLenum = 0x884E;
pub const GL_DEPTH_COMPONENT: GLenum = 0x1902;
pub const GL_DEPTH_COMPONENT24: GLenum = 0x81A6;
pub const GL_MAX_SAMPLES: GLenum = 0x8D57;
pub const GL_RENDERBUFFER_SAMPLES: GLenum = 0x8CAB;
pub const GL_ETC1_RGB8_OES: GLenum = 0x8D64;
pub const GL_COMPRESSED_RGB_S3TC_DXT1_EXT: GLenum = 0x83F0;
pub const GL_COMPRESSED_RGB8_ETC2: GLenum = 0x9274;
pub const GL_COMPRESSED_RGBA_ASTC_4X4_KHR: GLenum = 0x93B0;
pub const GL_NUM_COMPRESSED_TEXTURE_FORMATS: GLenum = 0x86A2;
pub const GL_COMPRESSED_TEXTURE_FORMATS: GLenum = 0x86A3;
pub const GL_COMPUTE_SHADER: GLenum = 0x91B9;
pub const GL_SHADER_STORAGE_BUFFER: GLenum = 0x90D2;
pub const GL_SHADER_STORAGE_BARRIER_BIT: GLbitfield = 0x2000;
pub const GL_TEXTURE_FETCH_BARRIER_BIT: GLbitfield = 0x0008;
pub const GL_SHADER_IMAGE_ACCESS_BARRIER_BIT: GLbitfield = 0x0020;
pub const GL_WRITE_ONLY: GLenum = 0x88B9;
pub const GL_DYNAMIC_COPY: GLenum = 0x88EA;
pub const GL_LUMINANCE_ALPHA: GLenum = 0x190A;
pub const GL_POLYGON_OFFSET_FILL: GLenum = 0x8037;
pub const GL_R32UI: GLenum = 0x8236;

/// The browser's WebGL 1 is GLES 2.0 without some things that drivers allow.
/// Where a test needs one of them it goes another way to the same pixels.
pub const WEBGL: bool = cfg!(target_os = "emscripten");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlDialect {
    Es2,
    Es3,
    /// Desktop OpenGL 3.3 Core emulating GLES 2.0 or GLES 3.0 dialects.
    Gl33CompatEs2,
    Gl33CompatEs3,
}

impl GlDialect {
    pub fn is_es2(self) -> bool {
        matches!(self, GlDialect::Es2 | GlDialect::Gl33CompatEs2)
    }

    pub fn is_gl33(self) -> bool {
        matches!(self, GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3)
    }

    pub fn label(self) -> &'static str {
        match self {
            GlDialect::Es2 => "es2",
            GlDialect::Es3 => "es3",
            GlDialect::Gl33CompatEs2 => "gl33-compat-es2",
            GlDialect::Gl33CompatEs3 => "gl33-compat",
        }
    }
}

/// Dynamically loaded OpenGL / OpenGL ES function table.
pub struct GlFns {
    pub get_error: unsafe extern "system" fn() -> GLenum,
    pub get_string: unsafe extern "system" fn(GLenum) -> *const u8,
    pub get_integerv: unsafe extern "system" fn(GLenum, *mut GLint),
    pub finish: unsafe extern "system" fn(),
    pub flush: unsafe extern "system" fn(),
    pub viewport: unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei),
    pub scissor: unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei),
    pub enable: unsafe extern "system" fn(GLenum),
    pub disable: unsafe extern "system" fn(GLenum),
    pub clear_color: unsafe extern "system" fn(GLfloat, GLfloat, GLfloat, GLfloat),
    pub clear_depthf: Option<unsafe extern "system" fn(GLfloat)>,
    pub clear_depth: Option<unsafe extern "system" fn(f64)>,
    pub clear_stencil: unsafe extern "system" fn(GLint),
    pub clear: unsafe extern "system" fn(GLbitfield),
    pub color_mask: unsafe extern "system" fn(GLboolean, GLboolean, GLboolean, GLboolean),
    pub depth_mask: unsafe extern "system" fn(GLboolean),
    pub depth_func: unsafe extern "system" fn(GLenum),
    pub cull_face: unsafe extern "system" fn(GLenum),
    pub front_face: unsafe extern "system" fn(GLenum),
    pub blend_color: unsafe extern "system" fn(GLfloat, GLfloat, GLfloat, GLfloat),
    /// Core since GLES 2.0: framebuffer → bound texture sub-rect copy.
    pub copy_tex_sub_image_2d: unsafe extern "system" fn(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei),
    pub blend_func_separate: unsafe extern "system" fn(GLenum, GLenum, GLenum, GLenum),
    pub blend_equation_separate: unsafe extern "system" fn(GLenum, GLenum),
    pub stencil_func_separate: unsafe extern "system" fn(GLenum, GLenum, GLint, GLuint),
    pub stencil_op_separate: unsafe extern "system" fn(GLenum, GLenum, GLenum, GLenum),
    pub stencil_mask: unsafe extern "system" fn(GLuint),
    pub pixel_storei: unsafe extern "system" fn(GLenum, GLint),
    pub read_pixels: unsafe extern "system" fn(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void),

    pub gen_framebuffers: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub delete_framebuffers: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub bind_framebuffer: unsafe extern "system" fn(GLenum, GLuint),
    pub framebuffer_texture_2d: unsafe extern "system" fn(GLenum, GLenum, GLenum, GLuint, GLint),
    pub framebuffer_renderbuffer: unsafe extern "system" fn(GLenum, GLenum, GLenum, GLuint),
    pub check_framebuffer_status: unsafe extern "system" fn(GLenum) -> GLenum,
    pub gen_renderbuffers: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub delete_renderbuffers: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub bind_renderbuffer: unsafe extern "system" fn(GLenum, GLuint),
    pub renderbuffer_storage: unsafe extern "system" fn(GLenum, GLenum, GLsizei, GLsizei),

    pub gen_textures: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub delete_textures: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub bind_texture: unsafe extern "system" fn(GLenum, GLuint),
    pub active_texture: unsafe extern "system" fn(GLenum),
    pub tex_image_2d:
        unsafe extern "system" fn(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, *const c_void),
    pub tex_sub_image_2d:
        unsafe extern "system" fn(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *const c_void),
    pub tex_parameteri: unsafe extern "system" fn(GLenum, GLenum, GLint),
    pub generate_mipmap: unsafe extern "system" fn(GLenum),

    pub gen_buffers: unsafe extern "system" fn(GLsizei, *mut GLuint),
    pub delete_buffers: unsafe extern "system" fn(GLsizei, *const GLuint),
    pub bind_buffer: unsafe extern "system" fn(GLenum, GLuint),
    pub buffer_data: unsafe extern "system" fn(GLenum, GLsizeiptr, *const c_void, GLenum),
    pub buffer_sub_data: unsafe extern "system" fn(GLenum, GLintptr, GLsizeiptr, *const c_void),

    pub create_shader: unsafe extern "system" fn(GLenum) -> GLuint,
    pub delete_shader: unsafe extern "system" fn(GLuint),
    pub shader_source: unsafe extern "system" fn(GLuint, GLsizei, *const *const c_char, *const GLint),
    pub compile_shader: unsafe extern "system" fn(GLuint),
    pub get_shaderiv: unsafe extern "system" fn(GLuint, GLenum, *mut GLint),
    pub get_shader_info_log: unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub create_program: unsafe extern "system" fn() -> GLuint,
    pub delete_program: unsafe extern "system" fn(GLuint),
    pub attach_shader: unsafe extern "system" fn(GLuint, GLuint),
    pub link_program: unsafe extern "system" fn(GLuint),
    pub get_programiv: unsafe extern "system" fn(GLuint, GLenum, *mut GLint),
    pub get_program_info_log: unsafe extern "system" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub use_program: unsafe extern "system" fn(GLuint),
    pub get_uniform_location: unsafe extern "system" fn(GLuint, *const c_char) -> GLint,
    pub get_attrib_location: unsafe extern "system" fn(GLuint, *const c_char) -> GLint,
    pub bind_attrib_location: unsafe extern "system" fn(GLuint, GLuint, *const c_char),
    pub uniform1i: unsafe extern "system" fn(GLint, GLint),
    pub uniform1f: unsafe extern "system" fn(GLint, GLfloat),
    pub uniform4fv: unsafe extern "system" fn(GLint, GLsizei, *const GLfloat),
    pub uniform_matrix4fv: unsafe extern "system" fn(GLint, GLsizei, GLboolean, *const GLfloat),

    pub enable_vertex_attrib_array: unsafe extern "system" fn(GLuint),
    pub disable_vertex_attrib_array: unsafe extern "system" fn(GLuint),
    pub vertex_attrib_pointer: unsafe extern "system" fn(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void),
    pub draw_arrays: unsafe extern "system" fn(GLenum, GLint, GLsizei),
    pub draw_elements: unsafe extern "system" fn(GLenum, GLsizei, GLenum, *const c_void),

    // ES 3.0 / GL 3.3 / optional extensions
    pub gen_vertex_arrays: Option<unsafe extern "system" fn(GLsizei, *mut GLuint)>,
    pub delete_vertex_arrays: Option<unsafe extern "system" fn(GLsizei, *const GLuint)>,
    pub bind_vertex_array: Option<unsafe extern "system" fn(GLuint)>,
    pub draw_arrays_instanced: Option<unsafe extern "system" fn(GLenum, GLint, GLsizei, GLsizei)>,
    pub draw_elements_instanced: Option<unsafe extern "system" fn(GLenum, GLsizei, GLenum, *const c_void, GLsizei)>,
    pub vertex_attrib_divisor: Option<unsafe extern "system" fn(GLuint, GLuint)>,
    pub vertex_attrib_ipointer: Option<unsafe extern "system" fn(GLuint, GLint, GLenum, GLsizei, *const c_void)>,
    pub get_uniform_block_index: Option<unsafe extern "system" fn(GLuint, *const c_char) -> GLuint>,
    pub uniform_block_binding: Option<unsafe extern "system" fn(GLuint, GLuint, GLuint)>,
    pub bind_buffer_base: Option<unsafe extern "system" fn(GLenum, GLuint, GLuint)>,
    pub tex_image_3d: Option<
        unsafe extern "system" fn(
            GLenum,
            GLint,
            GLint,
            GLsizei,
            GLsizei,
            GLsizei,
            GLint,
            GLenum,
            GLenum,
            *const c_void,
        ),
    >,
    pub draw_buffers: Option<unsafe extern "system" fn(GLsizei, *const GLenum)>,
    pub blit_framebuffer:
        Option<unsafe extern "system" fn(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum)>,
    pub primitive_restart_index: Option<unsafe extern "system" fn(GLuint)>,
    pub get_stringi: Option<unsafe extern "system" fn(GLenum, GLuint) -> *const u8>,
    pub map_buffer_range: Option<unsafe extern "system" fn(GLenum, GLintptr, GLsizeiptr, GLbitfield) -> *mut c_void>,
    pub unmap_buffer: Option<unsafe extern "system" fn(GLenum) -> GLboolean>,
    pub framebuffer_fetch_barrier_ext: Option<unsafe extern "system" fn()>,
    pub copy_image_sub_data: Option<CopyImageSubDataFn>,
    // G12 (all optional; capability-checked per test)
    pub renderbuffer_storage_multisample: Option<unsafe extern "system" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei)>,
    pub get_renderbuffer_parameteriv: Option<unsafe extern "system" fn(GLenum, GLenum, *mut GLint)>,
    pub compressed_tex_image_2d:
        Option<unsafe extern "system" fn(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, *const c_void)>,
    pub tex_storage_2d: Option<unsafe extern "system" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei)>,
    pub dispatch_compute: Option<unsafe extern "system" fn(GLuint, GLuint, GLuint)>,
    pub memory_barrier: Option<unsafe extern "system" fn(GLbitfield)>,
    pub bind_image_texture: Option<unsafe extern "system" fn(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum)>,
    pub invalidate_framebuffer: Option<unsafe extern "system" fn(GLenum, GLsizei, *const GLenum)>,
    pub read_buffer: Option<unsafe extern "system" fn(GLenum)>,
}

pub type CopyImageSubDataFn = unsafe extern "system" fn(
    GLuint,
    GLenum,
    GLint,
    GLint,
    GLint,
    GLint,
    GLuint,
    GLenum,
    GLint,
    GLint,
    GLint,
    GLint,
    GLsizei,
    GLsizei,
    GLsizei,
);

impl GlFns {
    pub fn load_with(mut get_proc: impl FnMut(&CStr) -> *const c_void) -> Result<Self, String> {
        macro_rules! req {
            ($name:literal) => {{
                let p = get_proc(CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()).unwrap());
                if p.is_null() {
                    return Err(format!("missing required GL symbol {}", $name));
                }
                unsafe { std::mem::transmute(p) }
            }};
        }
        macro_rules! opt {
            ($($name:literal),+ $(,)?) => {{
                let mut found: *const c_void = std::ptr::null();
                $(
                    if found.is_null() {
                        found = get_proc(CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()).unwrap());
                    }
                )+
                if found.is_null() { None } else { Some(unsafe { std::mem::transmute(found) }) }
            }};
        }

        Ok(Self {
            get_error: req!("glGetError"),
            get_string: req!("glGetString"),
            get_integerv: req!("glGetIntegerv"),
            finish: req!("glFinish"),
            flush: req!("glFlush"),
            viewport: req!("glViewport"),
            scissor: req!("glScissor"),
            enable: req!("glEnable"),
            disable: req!("glDisable"),
            clear_color: req!("glClearColor"),
            clear_depthf: opt!("glClearDepthf"),
            clear_depth: opt!("glClearDepth"),
            clear_stencil: req!("glClearStencil"),
            clear: req!("glClear"),
            color_mask: req!("glColorMask"),
            depth_mask: req!("glDepthMask"),
            depth_func: req!("glDepthFunc"),
            cull_face: req!("glCullFace"),
            front_face: req!("glFrontFace"),
            blend_color: req!("glBlendColor"),
            copy_tex_sub_image_2d: req!("glCopyTexSubImage2D"),
            blend_func_separate: req!("glBlendFuncSeparate"),
            blend_equation_separate: req!("glBlendEquationSeparate"),
            stencil_func_separate: req!("glStencilFuncSeparate"),
            stencil_op_separate: req!("glStencilOpSeparate"),
            stencil_mask: req!("glStencilMask"),
            pixel_storei: req!("glPixelStorei"),
            read_pixels: req!("glReadPixels"),

            gen_framebuffers: req!("glGenFramebuffers"),
            delete_framebuffers: req!("glDeleteFramebuffers"),
            bind_framebuffer: req!("glBindFramebuffer"),
            framebuffer_texture_2d: req!("glFramebufferTexture2D"),
            framebuffer_renderbuffer: req!("glFramebufferRenderbuffer"),
            check_framebuffer_status: req!("glCheckFramebufferStatus"),
            gen_renderbuffers: req!("glGenRenderbuffers"),
            delete_renderbuffers: req!("glDeleteRenderbuffers"),
            bind_renderbuffer: req!("glBindRenderbuffer"),
            renderbuffer_storage: req!("glRenderbufferStorage"),

            gen_textures: req!("glGenTextures"),
            delete_textures: req!("glDeleteTextures"),
            bind_texture: req!("glBindTexture"),
            active_texture: req!("glActiveTexture"),
            tex_image_2d: req!("glTexImage2D"),
            tex_sub_image_2d: req!("glTexSubImage2D"),
            tex_parameteri: req!("glTexParameteri"),
            generate_mipmap: req!("glGenerateMipmap"),

            gen_buffers: req!("glGenBuffers"),
            delete_buffers: req!("glDeleteBuffers"),
            bind_buffer: req!("glBindBuffer"),
            buffer_data: req!("glBufferData"),
            buffer_sub_data: req!("glBufferSubData"),

            create_shader: req!("glCreateShader"),
            delete_shader: req!("glDeleteShader"),
            shader_source: req!("glShaderSource"),
            compile_shader: req!("glCompileShader"),
            get_shaderiv: req!("glGetShaderiv"),
            get_shader_info_log: req!("glGetShaderInfoLog"),
            create_program: req!("glCreateProgram"),
            delete_program: req!("glDeleteProgram"),
            attach_shader: req!("glAttachShader"),
            link_program: req!("glLinkProgram"),
            get_programiv: req!("glGetProgramiv"),
            get_program_info_log: req!("glGetProgramInfoLog"),
            use_program: req!("glUseProgram"),
            get_uniform_location: req!("glGetUniformLocation"),
            get_attrib_location: req!("glGetAttribLocation"),
            bind_attrib_location: req!("glBindAttribLocation"),
            uniform1i: req!("glUniform1i"),
            uniform1f: req!("glUniform1f"),
            uniform4fv: req!("glUniform4fv"),
            uniform_matrix4fv: req!("glUniformMatrix4fv"),

            enable_vertex_attrib_array: req!("glEnableVertexAttribArray"),
            disable_vertex_attrib_array: req!("glDisableVertexAttribArray"),
            vertex_attrib_pointer: req!("glVertexAttribPointer"),
            draw_arrays: req!("glDrawArrays"),
            draw_elements: req!("glDrawElements"),

            gen_vertex_arrays: opt!("glGenVertexArrays", "glGenVertexArraysOES"),
            delete_vertex_arrays: opt!("glDeleteVertexArrays", "glDeleteVertexArraysOES"),
            bind_vertex_array: opt!("glBindVertexArray", "glBindVertexArrayOES"),
            draw_arrays_instanced: opt!(
                "glDrawArraysInstanced",
                "glDrawArraysInstancedEXT",
                "glDrawArraysInstancedANGLE"
            ),
            draw_elements_instanced: opt!(
                "glDrawElementsInstanced",
                "glDrawElementsInstancedEXT",
                "glDrawElementsInstancedANGLE"
            ),
            vertex_attrib_divisor: opt!(
                "glVertexAttribDivisor",
                "glVertexAttribDivisorEXT",
                "glVertexAttribDivisorANGLE"
            ),
            vertex_attrib_ipointer: opt!("glVertexAttribIPointer"),
            get_uniform_block_index: opt!("glGetUniformBlockIndex"),
            uniform_block_binding: opt!("glUniformBlockBinding"),
            bind_buffer_base: opt!("glBindBufferBase"),
            tex_image_3d: opt!("glTexImage3D"),
            draw_buffers: opt!("glDrawBuffers"),
            blit_framebuffer: opt!("glBlitFramebuffer"),
            primitive_restart_index: opt!("glPrimitiveRestartIndex"),
            get_stringi: opt!("glGetStringi"),
            map_buffer_range: opt!("glMapBufferRange", "glMapBufferRangeEXT"),
            unmap_buffer: opt!("glUnmapBuffer", "glUnmapBufferOES"),
            framebuffer_fetch_barrier_ext: opt!("glFramebufferFetchBarrierEXT"),
            copy_image_sub_data: opt!("glCopyImageSubDataEXT", "glCopyImageSubDataOES", "glCopyImageSubData"),
            renderbuffer_storage_multisample: opt!("glRenderbufferStorageMultisample"),
            get_renderbuffer_parameteriv: opt!("glGetRenderbufferParameteriv"),
            compressed_tex_image_2d: opt!("glCompressedTexImage2D"),
            tex_storage_2d: opt!("glTexStorage2D", "glTexStorage2DEXT"),
            dispatch_compute: opt!("glDispatchCompute"),
            memory_barrier: opt!("glMemoryBarrier"),
            bind_image_texture: opt!("glBindImageTexture"),
            invalidate_framebuffer: opt!("glInvalidateFramebuffer"),
            read_buffer: opt!("glReadBuffer"),
        })
    }

    pub fn string(&self, name: GLenum) -> String {
        let p = unsafe { (self.get_string)(name) };
        if p.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(p.cast()) }.to_string_lossy().trim().to_string()
    }

    /// Collects the extension list on Desktop GL 3.3 Core via `glGetStringi` without triggering `GL_INVALID_ENUM`.
    pub fn extensions_core(&self) -> String {
        let Some(get_si) = self.get_stringi else {
            return String::new();
        };
        let mut count = 0;
        unsafe { (self.get_integerv)(GL_NUM_EXTENSIONS, &mut count) };
        let mut out = String::new();
        for i in 0..count.max(0) as GLuint {
            let p = unsafe { get_si(GL_EXTENSIONS, i) };
            if !p.is_null() {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&unsafe { CStr::from_ptr(p.cast()) }.to_string_lossy());
            }
        }
        out
    }

    pub fn clear_depth_val(&self, d: f32) {
        unsafe {
            if let Some(f) = self.clear_depthf {
                f(d);
            } else if let Some(f) = self.clear_depth {
                f(d as f64);
            }
        }
    }

    pub fn compile_program(&self, vs_src: &str, fs_src: &str, attribs: &[(u32, &str)]) -> Result<GLuint, String> {
        let vs = self.compile_shader(GL_VERTEX_SHADER, vs_src)?;
        let fs = match self.compile_shader(GL_FRAGMENT_SHADER, fs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe { (self.delete_shader)(vs) };
                return Err(e);
            }
        };
        let prog = unsafe { (self.create_program)() };
        if prog == 0 {
            unsafe {
                (self.delete_shader)(vs);
                (self.delete_shader)(fs);
            }
            return Err("glCreateProgram returned 0".into());
        }
        unsafe {
            (self.attach_shader)(prog, vs);
            (self.attach_shader)(prog, fs);
            for &(loc, name) in attribs {
                if let Ok(c) = CString::new(name) {
                    (self.bind_attrib_location)(prog, loc, c.as_ptr());
                }
            }
            (self.link_program)(prog);
            (self.delete_shader)(vs);
            (self.delete_shader)(fs);
            let mut ok = 0;
            (self.get_programiv)(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let mut len = 0;
                (self.get_programiv)(prog, GL_INFO_LOG_LENGTH, &mut len);
                let mut buf = vec![0u8; len.clamp(1, 4096) as usize];
                let mut out_len = 0;
                (self.get_program_info_log)(prog, buf.len() as GLsizei, &mut out_len, buf.as_mut_ptr().cast());
                buf.truncate(out_len.max(0) as usize);
                (self.delete_program)(prog);
                return Err(format!("program link failed: {}", String::from_utf8_lossy(&buf).trim()));
            }
        }
        Ok(prog)
    }

    /// Compiles and links a compute-only program (GLES 3.1 / GL 4.3).
    pub fn compile_compute_program(&self, cs_src: &str) -> Result<GLuint, String> {
        let cs = self.compile_shader(GL_COMPUTE_SHADER, cs_src)?;
        unsafe {
            let prog = (self.create_program)();
            if prog == 0 {
                (self.delete_shader)(cs);
                return Err("glCreateProgram returned 0".into());
            }
            (self.attach_shader)(prog, cs);
            (self.link_program)(prog);
            (self.delete_shader)(cs);
            let mut ok = 0;
            (self.get_programiv)(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let mut len = 0;
                (self.get_programiv)(prog, GL_INFO_LOG_LENGTH, &mut len);
                let mut buf = vec![0u8; len.clamp(1, 4096) as usize];
                let mut out_len = 0;
                (self.get_program_info_log)(prog, buf.len() as GLsizei, &mut out_len, buf.as_mut_ptr().cast());
                buf.truncate(out_len.max(0) as usize);
                (self.delete_program)(prog);
                return Err(format!("compute program link failed: {}", String::from_utf8_lossy(&buf).trim()));
            }
            Ok(prog)
        }
    }

    pub fn compile_shader(&self, kind: GLenum, src: &str) -> Result<GLuint, String> {
        let csrc = CString::new(src).map_err(|_| "shader source contains NUL byte".to_string())?;
        let sh = unsafe { (self.create_shader)(kind) };
        if sh == 0 {
            return Err("glCreateShader returned 0".into());
        }
        let ptr = csrc.as_ptr();
        unsafe {
            (self.shader_source)(sh, 1, &ptr, std::ptr::null());
            (self.compile_shader)(sh);
            let mut ok = 0;
            (self.get_shaderiv)(sh, GL_COMPILE_STATUS, &mut ok);
            if ok == 0 {
                let mut len = 0;
                (self.get_shaderiv)(sh, GL_INFO_LOG_LENGTH, &mut len);
                let mut buf = vec![0u8; len.clamp(1, 4096) as usize];
                let mut out_len = 0;
                (self.get_shader_info_log)(sh, buf.len() as GLsizei, &mut out_len, buf.as_mut_ptr().cast());
                buf.truncate(out_len.max(0) as usize);
                (self.delete_shader)(sh);
                let stage = match kind {
                    GL_VERTEX_SHADER => "vertex",
                    GL_COMPUTE_SHADER => "compute",
                    _ => "fragment",
                };
                return Err(format!("{stage} shader compile failed: {}", String::from_utf8_lossy(&buf).trim()));
            }
        }
        Ok(sh)
    }

    pub fn uloc(&self, prog: GLuint, name: &CStr) -> GLint {
        unsafe { (self.get_uniform_location)(prog, name.as_ptr()) }
    }
}

pub fn has_extension_token(exts: &str, name: &str) -> bool {
    exts.split_whitespace().any(|e| e == name)
}

/// Active headless GLES / desktop GL context plus metadata and capabilities.
pub struct GlContext {
    pub gl: GlFns,
    /// The loader that filled `gl`, for the commands that `gl` does not name.
    pub load: GetProc,
    pub info: ApiInfo,
    pub dialect: GlDialect,
    pub has_instancing: bool,
    pub has_oes_derivatives: bool,
    pub has_packed_depth_stencil: bool,
    pub has_ext_fbfetch: bool,
    pub has_ext_fbfetch_non_coherent: bool,
    pub has_ext_copy_image: bool,
    pub has_ext_blend_func_extended: bool,
    /// Context `(major, minor)` parsed from `GL_VERSION` (ES or desktop).
    pub gl_version: (u32, u32),
    /// Space-separated extension list (via `glGetStringi` on desktop core profiles).
    pub extensions: String,
    /// The same for EGL, where the context comes from it: of the client and of the display.
    pub egl_extensions: String,
    pub egl_version: (i32, i32),
    pub default_vao: GLuint,
    _guard: PlatformGuard,
}

/// EGL itself, for what only it can do.
#[cfg(target_os = "linux")]
pub struct Egl {
    pub display: *mut c_void,
    pub config: *mut c_void,
    pub context: *mut c_void,
    lib: *mut c_void,
    get_proc: unsafe extern "C" fn(*const c_char) -> *const c_void,
}

#[cfg(target_os = "linux")]
impl Egl {
    pub fn address(&self, name: &CStr) -> *const c_void {
        let p = unsafe { libc::dlsym(self.lib, name.as_ptr()) };
        if p.is_null() {
            unsafe { (self.get_proc)(name.as_ptr()) }
        } else {
            p
        }
    }
}

#[cfg(target_os = "linux")]
impl GlContext {
    /// Starts over with a new context. Everything that belonged to the old one is gone.
    pub fn renew(&mut self) -> Result<(), String> {
        self.default_vao = 0;
        self._guard.renew()
    }

    pub fn egl(&self) -> Egl {
        self._guard.egl()
    }
}

impl Drop for GlContext {
    fn drop(&mut self) {
        if self.default_vao != 0 {
            if let Some(del) = self.gl.delete_vertex_arrays {
                unsafe { del(1, &self.default_vao) };
            }
        }
    }
}

pub fn probe(api: GraphicsApi, allow_software: bool) -> ApiAvailability {
    match create_context(api, allow_software) {
        Ok(ctx) => ApiAvailability::ok(ctx.info.clone()),
        Err((en, zh)) => ApiAvailability::unavailable(api, en, zh),
    }
}

pub fn create_context(api: GraphicsApi, allow_software: bool) -> Result<GlContext, (String, String)> {
    platform::create_context(api, allow_software, 0).map(finish_context)
}

/// Like `create_context`, but requests an ES 3.1 context (for compute) when `api` is GLES 3,
/// falling back to the regular ES 3.0 request so the caller can report the exposed version.
pub fn create_context_es31(api: GraphicsApi, allow_software: bool) -> Result<GlContext, (String, String)> {
    if api == GraphicsApi::Gles3 {
        if let Ok(c) = platform::create_context(api, allow_software, 1) {
            return Ok(finish_context(c));
        }
    }
    create_context(api, allow_software)
}

fn finish_context(mut c: GlContext) -> GlContext {
    c.gl_version = parse_gl_version(&c.info.driver_version);
    c.extensions = if c.dialect.is_gl33() { c.gl.extensions_core() } else { c.gl.string(GL_EXTENSIONS) };
    if WEBGL {
        c.extensions += &gles_names(&c.extensions);
    }
    c
}

/// The names in GLES of the extensions that WebGL lists under a name of its own.
fn gles_names(webgl: &str) -> String {
    let names = [
        ("WEBGL_compressed_texture_etc1", "GL_OES_compressed_ETC1_RGB8_texture"),
        ("WEBGL_compressed_texture_s3tc", "GL_EXT_texture_compression_s3tc"),
    ];
    names.iter().filter(|n| has_extension_token(webgl, n.0)).map(|n| format!(" {}", n.1)).collect()
}

/// Parses `(major, minor)` from `"OpenGL ES 3.2 Mesa ..."`, `"4.1 Metal - 90.5"`, `"WebGL 1.0"`.
pub fn parse_gl_version(s: &str) -> (u32, u32) {
    let b = s.as_bytes();
    for i in 0..b.len() {
        if b[i].is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            let rest = &s[i..];
            let mut it = rest.split(|c: char| !c.is_ascii_digit());
            if let (Some(maj), Some(min)) = (it.next(), it.next()) {
                if rest.as_bytes().get(maj.len()) == Some(&b'.') {
                    if let (Ok(a), Ok(m)) = (maj.parse(), min.parse()) {
                        return (a, m);
                    }
                }
            }
        }
    }
    (0, 0)
}

fn check_software_policy(renderer: &str, allow_software: bool) -> Result<bool, (String, String)> {
    let sw = is_software_renderer(renderer);
    if sw && !allow_software {
        return Err((
            format!(
                "software GLES rasterizer rejected ({renderer}); hardware GPU required (pass --allow-software to override)"
            ),
            format!("检测到软件光栅化（{renderer}），默认仅允许硬件 GPU（CLI 可加 --allow-software 覆盖）"),
        ));
    }
    Ok(sw)
}

// ============================================================================
// Platform 1: Linux / Gizlet OS (Dynamic EGL Surfaceless / GBM Render Node)
// ============================================================================

#[cfg(target_os = "linux")]
type PlatformGuard = platform::LinuxEglGuard;

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    type EGLDisplay = *mut c_void;
    type EGLConfig = *mut c_void;
    type EGLContext = *mut c_void;
    type EGLSurface = *mut c_void;
    type EGLBoolean = c_uint;
    type EGLint = c_int;
    type EGLenum = c_uint;

    const EGL_FALSE: EGLBoolean = 0;
    const EGL_NONE: EGLint = 0x3038;
    const EGL_EXTENSIONS: EGLint = 0x3055;
    const EGL_RED_SIZE: EGLint = 0x3024;
    const EGL_GREEN_SIZE: EGLint = 0x3023;
    const EGL_BLUE_SIZE: EGLint = 0x3022;
    const EGL_ALPHA_SIZE: EGLint = 0x3021;
    const EGL_SURFACE_TYPE: EGLint = 0x3033;
    const EGL_RENDERABLE_TYPE: EGLint = 0x3040;
    const EGL_PBUFFER_BIT: EGLint = 0x0001;
    const EGL_OPENGL_ES2_BIT: EGLint = 0x0004;
    const EGL_OPENGL_ES3_BIT: EGLint = 0x0040;
    const EGL_OPENGL_ES_API: EGLenum = 0x30A0;
    const EGL_CONTEXT_MAJOR_VERSION: EGLint = 0x3098;
    const EGL_CONTEXT_MINOR_VERSION: EGLint = 0x30FB;
    const EGL_WIDTH: EGLint = 0x3057;
    const EGL_HEIGHT: EGLint = 0x3056;
    const EGL_PLATFORM_GBM_KHR: EGLenum = 0x31D7;
    const EGL_PLATFORM_SURFACELESS_MESA: EGLenum = 0x31DD;

    pub struct LinuxEglGuard {
        egl_lib: *mut c_void,
        gles_lib: *mut c_void,
        gbm_lib: *mut c_void,
        gbm_dev: *mut c_void,
        drm_fd: c_int,
        display: EGLDisplay,
        surface: EGLSurface,
        context: EGLContext,
        config: EGLConfig,
        attributes: Vec<EGLint>,
        create_context: unsafe extern "C" fn(EGLDisplay, EGLConfig, EGLContext, *const EGLint) -> EGLContext,
        get_proc: unsafe extern "C" fn(*const c_char) -> *const c_void,
        make_current: unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> EGLBoolean,
        destroy_surface: unsafe extern "C" fn(EGLDisplay, EGLSurface) -> EGLBoolean,
        destroy_context: unsafe extern "C" fn(EGLDisplay, EGLContext) -> EGLBoolean,
        terminate: unsafe extern "C" fn(EGLDisplay) -> EGLBoolean,
        gbm_destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    }

    impl LinuxEglGuard {
        /// Puts a new context of the same kind in the place of this one.
        pub fn renew(&mut self) -> Result<(), String> {
            unsafe {
                let none = std::ptr::null_mut();
                let fresh = (self.create_context)(self.display, self.config, none, self.attributes.as_ptr());
                if fresh.is_null() {
                    return Err("the driver makes no second context".into());
                }
                if (self.make_current)(self.display, self.surface, self.surface, fresh) == EGL_FALSE {
                    (self.destroy_context)(self.display, fresh);
                    return Err("the second context cannot be used".into());
                }
                (self.destroy_context)(self.display, self.context);
                self.context = fresh;
            }
            Ok(())
        }

        pub fn egl(&self) -> Egl {
            let &Self { display, config, context, egl_lib: lib, get_proc, .. } = self;
            Egl { display, config, context, lib, get_proc }
        }
    }

    impl Drop for LinuxEglGuard {
        fn drop(&mut self) {
            unsafe {
                if !self.display.is_null() {
                    let _ = (self.make_current)(
                        self.display,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                    if !self.surface.is_null() {
                        let _ = (self.destroy_surface)(self.display, self.surface);
                    }
                    if !self.context.is_null() {
                        let _ = (self.destroy_context)(self.display, self.context);
                    }
                    let _ = (self.terminate)(self.display);
                }
                if let (Some(destroy), false) = (self.gbm_destroy, self.gbm_dev.is_null()) {
                    destroy(self.gbm_dev);
                }
                if self.drm_fd >= 0 {
                    libc::close(self.drm_fd);
                }
                // Keep loaded shared libraries open for process lifetime (short-lived worker)
                // to avoid driver teardown bugs in experimental ICDs.
                let _ = (self.egl_lib, self.gles_lib, self.gbm_lib);
            }
        }
    }

    unsafe fn dlopen_any(names: &[&CStr]) -> *mut c_void {
        for name in names {
            let h = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if !h.is_null() {
                return h;
            }
        }
        std::ptr::null_mut()
    }

    pub fn create_context(
        api: GraphicsApi,
        allow_software: bool,
        es_minor: i32,
    ) -> Result<GlContext, (String, String)> {
        unsafe {
            let egl_lib = dlopen_any(&[c"libEGL.so.1", c"libEGL.so"]);
            if egl_lib.is_null() {
                return Err(("libEGL.so.1 not found".into(), "未找到 libEGL.so.1 动态库".into()));
            }
            let gles_lib = dlopen_any(&[c"libGLESv2.so.2", c"libGLESv2.so"]);
            if gles_lib.is_null() {
                return Err(("libGLESv2.so.2 not found".into(), "未找到 libGLESv2.so.2 动态库".into()));
            }
            macro_rules! egl_sym {
                ($name:literal) => {{
                    let p = libc::dlsym(egl_lib, concat!($name, "\0").as_ptr().cast());
                    if p.is_null() {
                        return Err((format!("missing EGL symbol {}", $name), format!("缺少 EGL 符号 {}", $name)));
                    }
                    std::mem::transmute(p)
                }};
            }

            let egl_get_proc: unsafe extern "C" fn(*const c_char) -> *const c_void = egl_sym!("eglGetProcAddress");
            let egl_get_error: unsafe extern "C" fn() -> EGLint = egl_sym!("eglGetError");
            let egl_get_display: unsafe extern "C" fn(*mut c_void) -> EGLDisplay = egl_sym!("eglGetDisplay");
            let egl_initialize: unsafe extern "C" fn(EGLDisplay, *mut EGLint, *mut EGLint) -> EGLBoolean =
                egl_sym!("eglInitialize");
            let egl_terminate: unsafe extern "C" fn(EGLDisplay) -> EGLBoolean = egl_sym!("eglTerminate");
            let egl_bind_api: unsafe extern "C" fn(EGLenum) -> EGLBoolean = egl_sym!("eglBindAPI");
            let egl_choose_config: unsafe extern "C" fn(
                EGLDisplay,
                *const EGLint,
                *mut EGLConfig,
                EGLint,
                *mut EGLint,
            ) -> EGLBoolean = egl_sym!("eglChooseConfig");
            let egl_create_context: unsafe extern "C" fn(
                EGLDisplay,
                EGLConfig,
                EGLContext,
                *const EGLint,
            ) -> EGLContext = egl_sym!("eglCreateContext");
            let egl_destroy_context: unsafe extern "C" fn(EGLDisplay, EGLContext) -> EGLBoolean =
                egl_sym!("eglDestroyContext");
            let egl_create_pbuffer: unsafe extern "C" fn(EGLDisplay, EGLConfig, *const EGLint) -> EGLSurface =
                egl_sym!("eglCreatePbufferSurface");
            let egl_destroy_surface: unsafe extern "C" fn(EGLDisplay, EGLSurface) -> EGLBoolean =
                egl_sym!("eglDestroySurface");
            let egl_make_current: unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> EGLBoolean =
                egl_sym!("eglMakeCurrent");

            let get_platform_display: Option<unsafe extern "C" fn(EGLenum, *mut c_void, *const isize) -> EGLDisplay> = {
                let p = libc::dlsym(egl_lib, c"eglGetPlatformDisplay".as_ptr());
                let p = if p.is_null() { egl_get_proc(c"eglGetPlatformDisplayEXT".as_ptr()) as *mut c_void } else { p };
                (!p.is_null()).then(|| std::mem::transmute(p))
            };

            let mut display: EGLDisplay = std::ptr::null_mut();
            let mut gbm_lib: *mut c_void = std::ptr::null_mut();
            let mut gbm_dev: *mut c_void = std::ptr::null_mut();
            let mut gbm_destroy: Option<unsafe extern "C" fn(*mut c_void)> = None;
            let mut drm_fd: c_int = -1;
            let (mut maj, mut min) = (0, 0);

            // 1. Try EGL_PLATFORM_SURFACELESS_MESA (zero DRM Master contention!)
            if let Some(gpd) = get_platform_display {
                let d = gpd(EGL_PLATFORM_SURFACELESS_MESA, std::ptr::null_mut(), std::ptr::null());
                if !d.is_null() && egl_initialize(d, &mut maj, &mut min) != EGL_FALSE {
                    display = d;
                }
            }

            // 2. Fallback: GBM render node (/dev/dri/renderD128..131)
            if display.is_null() {
                if let Some(gpd) = get_platform_display {
                    gbm_lib = dlopen_any(&[c"libgbm.so.1", c"libgbm.so"]);
                    if !gbm_lib.is_null() {
                        let create_p = libc::dlsym(gbm_lib, c"gbm_create_device".as_ptr());
                        let destroy_p = libc::dlsym(gbm_lib, c"gbm_device_destroy".as_ptr());
                        if !create_p.is_null() && !destroy_p.is_null() {
                            let create_fn: unsafe extern "C" fn(c_int) -> *mut c_void = std::mem::transmute(create_p);
                            let destroy_fn: unsafe extern "C" fn(*mut c_void) = std::mem::transmute(destroy_p);
                            gbm_destroy = Some(destroy_fn);
                            for node in ["/dev/dri/renderD128", "/dev/dri/renderD129", "/dev/dri/renderD130"] {
                                let cpath = CString::new(std::ffi::OsStr::new(node).as_bytes()).unwrap();
                                let fd = libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
                                if fd < 0 {
                                    continue;
                                }
                                let dev = create_fn(fd);
                                if dev.is_null() {
                                    libc::close(fd);
                                    continue;
                                }
                                let d = gpd(EGL_PLATFORM_GBM_KHR, dev, std::ptr::null());
                                if !d.is_null() && egl_initialize(d, &mut maj, &mut min) != EGL_FALSE {
                                    drm_fd = fd;
                                    gbm_dev = dev;
                                    display = d;
                                    break;
                                }
                                destroy_fn(dev);
                                libc::close(fd);
                            }
                        }
                    }
                }
            }

            // 3. Last fallback: EGL_DEFAULT_DISPLAY
            if display.is_null() {
                let d = egl_get_display(std::ptr::null_mut());
                if !d.is_null() && egl_initialize(d, &mut maj, &mut min) != EGL_FALSE {
                    display = d;
                }
            }

            if display.is_null() {
                let err = egl_get_error();
                return Err((
                    format!("EGL headless display initialization failed (EGL error 0x{err:x})"),
                    format!("无头 EGL 显示初始化失败（EGL 错误 0x{err:x}）"),
                ));
            }

            let mut guard = LinuxEglGuard {
                egl_lib,
                gles_lib,
                gbm_lib,
                gbm_dev,
                drm_fd,
                display,
                surface: std::ptr::null_mut(),
                context: std::ptr::null_mut(),
                config: std::ptr::null_mut(),
                attributes: Vec::new(),
                create_context: egl_create_context,
                get_proc: egl_get_proc,
                make_current: egl_make_current,
                destroy_surface: egl_destroy_surface,
                destroy_context: egl_destroy_context,
                terminate: egl_terminate,
                gbm_destroy,
            };

            let _ = egl_bind_api(EGL_OPENGL_ES_API);

            let want_es3 = api == GraphicsApi::Gles3;
            let mut config: EGLConfig = std::ptr::null_mut();
            let mut n_cfg: EGLint = 0;

            let renderable_attempts: &[EGLint] =
                if want_es3 { &[EGL_OPENGL_ES3_BIT, EGL_OPENGL_ES2_BIT] } else { &[EGL_OPENGL_ES2_BIT] };
            let surface_attempts: &[Option<EGLint>] = &[Some(EGL_PBUFFER_BIT), None];
            'cfg: for &rb in renderable_attempts {
                for &st in surface_attempts {
                    let mut attrs = vec![
                        EGL_RED_SIZE,
                        8,
                        EGL_GREEN_SIZE,
                        8,
                        EGL_BLUE_SIZE,
                        8,
                        EGL_ALPHA_SIZE,
                        8,
                        EGL_RENDERABLE_TYPE,
                        rb,
                    ];
                    if let Some(s) = st {
                        attrs.push(EGL_SURFACE_TYPE);
                        attrs.push(s);
                    }
                    attrs.push(EGL_NONE);
                    if egl_choose_config(display, attrs.as_ptr(), &mut config, 1, &mut n_cfg) != EGL_FALSE && n_cfg > 0
                    {
                        break 'cfg;
                    }
                }
            }
            if n_cfg == 0 || config.is_null() {
                // Some surfaceless drivers accept null config for eglCreateContext
                config = std::ptr::null_mut();
            }

            let es3_attrs = [EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, es_minor, EGL_NONE];
            let ctx_attrs: &[EGLint] = if want_es3 { &es3_attrs } else { &[EGL_CONTEXT_MAJOR_VERSION, 2, EGL_NONE] };
            let ctx = egl_create_context(display, config, std::ptr::null_mut(), ctx_attrs.as_ptr());
            if ctx.is_null() {
                let err = egl_get_error();
                return Err((
                    format!("{} context creation failed (EGL error 0x{err:x})", api.label()),
                    format!("{} 上下文创建失败（EGL 错误 0x{err:x}）", api.label()),
                ));
            }
            guard.context = ctx;
            guard.config = config;
            guard.attributes = ctx_attrs.to_vec();

            // Prefer surfaceless make-current; fall back to 16x16 pbuffer if unsupported
            if egl_make_current(display, std::ptr::null_mut(), std::ptr::null_mut(), ctx) == EGL_FALSE {
                let pbuf_attrs = [EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE];
                let pbuf = egl_create_pbuffer(display, config, pbuf_attrs.as_ptr());
                if pbuf.is_null() || egl_make_current(display, pbuf, pbuf, ctx) == EGL_FALSE {
                    let err = egl_get_error();
                    return Err((
                        format!("eglMakeCurrent failed for {} (EGL error 0x{err:x})", api.label()),
                        format!("{} 绑定无头上下文失败（EGL 错误 0x{err:x}）", api.label()),
                    ));
                }
                guard.surface = pbuf;
            }

            let load: GetProc = Box::new(move |name| {
                let p = libc::dlsym(gles_lib, name.as_ptr()) as *const c_void;
                if !p.is_null() {
                    p
                } else {
                    egl_get_proc(name.as_ptr())
                }
            });
            let gl = GlFns::load_with(&load).map_err(|e| (e.clone(), e))?;

            let vendor = gl.string(GL_VENDOR);
            let renderer = gl.string(GL_RENDERER);
            let version = gl.string(GL_VERSION);
            let glsl_version = gl.string(GL_SHADING_LANGUAGE_VERSION);
            if renderer.is_empty() {
                return Err((
                    format!("{} context returned empty GL_RENDERER", api.label()),
                    format!("{} 上下文未能返回有效显卡信息", api.label()),
                ));
            }
            if want_es3 {
                let mut gl_maj = 0;
                (gl.get_integerv)(GL_MAJOR_VERSION, &mut gl_maj);
                let ver_ok = gl_maj >= 3 || version.contains("ES 3.");
                if !ver_ok {
                    return Err((
                        format!("driver only exposed {version}; GLES 3.0 required"),
                        format!("驱动仅支持 {version}，不满足 GLES 3.0 要求"),
                    ));
                }
            }
            let software = check_software_policy(&renderer, allow_software)?;
            let exts = gl.string(GL_EXTENSIONS);
            let has_instancing = want_es3
                || (gl.draw_elements_instanced.is_some()
                    && gl.vertex_attrib_divisor.is_some()
                    && (exts.contains("EXT_instanced_arrays") || exts.contains("ANGLE_instanced_arrays")));
            let has_oes_derivatives = want_es3 || has_extension_token(&exts, "GL_OES_standard_derivatives");
            let has_packed_depth_stencil = want_es3 || has_extension_token(&exts, "GL_OES_packed_depth_stencil");
            let has_ext_fbfetch = has_extension_token(&exts, "GL_EXT_shader_framebuffer_fetch");
            let has_ext_fbfetch_non_coherent =
                has_extension_token(&exts, "GL_EXT_shader_framebuffer_fetch_non_coherent")
                    && gl.framebuffer_fetch_barrier_ext.is_some();
            let has_ext_copy_image = (has_extension_token(&exts, "GL_EXT_copy_image")
                || has_extension_token(&exts, "GL_OES_copy_image"))
                && gl.copy_image_sub_data.is_some();
            let has_ext_blend_func_extended = has_extension_token(&exts, "GL_EXT_blend_func_extended");

            let mut default_vao = 0;
            if want_es3 {
                if let (Some(gen), Some(bind)) = (gl.gen_vertex_arrays, gl.bind_vertex_array) {
                    gen(1, &mut default_vao);
                    bind(default_vao);
                }
            }

            let query: Option<unsafe extern "C" fn(EGLDisplay, EGLint) -> *const c_char> =
                std::mem::transmute(libc::dlsym(egl_lib, c"eglQueryString".as_ptr()));
            let mut egl_extensions = String::new();
            for of in [std::ptr::null_mut(), display] {
                let names = query.map_or(std::ptr::null(), |query| query(of, EGL_EXTENSIONS));
                if !names.is_null() {
                    egl_extensions += &CStr::from_ptr(names).to_string_lossy();
                    egl_extensions.push(' ');
                }
            }

            let dialect = if want_es3 { GlDialect::Es3 } else { GlDialect::Es2 };
            Ok(GlContext {
                gl,
                load,
                info: ApiInfo {
                    api,
                    dialect: dialect.label().into(),
                    api_version: None,
                    driver_vendor: vendor,
                    driver_renderer: renderer,
                    driver_version: version,
                    shader_version: glsl_version,
                    software_renderer: software,
                },
                dialect,
                has_instancing,
                has_oes_derivatives,
                has_packed_depth_stencil,
                has_ext_fbfetch,
                has_ext_fbfetch_non_coherent,
                has_ext_copy_image,
                has_ext_blend_func_extended,
                gl_version: (0, 0),
                extensions: String::new(),
                egl_extensions,
                egl_version: (maj, min),
                default_vao,
                _guard: guard,
            })
        }
    }
}

// ============================================================================
// Platform 2: macOS & Windows (Hidden OpenGL 3.3 Core Context in Worker)
// ============================================================================

#[cfg(any(target_os = "macos", target_os = "windows"))]
type PlatformGuard = platform::DesktopGlGuard;

#[cfg(any(target_os = "macos", target_os = "windows"))]
mod platform {
    use super::*;
    use raylib_sys::{self as ffi, ConfigFlags as F};

    pub struct DesktopGlGuard {
        opened: bool,
        #[cfg(target_os = "macos")]
        gl_handle: *mut c_void,
        #[cfg(windows)]
        opengl32: *mut c_void,
    }

    impl Drop for DesktopGlGuard {
        fn drop(&mut self) {
            if self.opened {
                unsafe { ffi::CloseWindow() };
            }
            let _ = {
                #[cfg(target_os = "macos")]
                {
                    self.gl_handle
                }
                #[cfg(windows)]
                {
                    self.opengl32
                }
            };
        }
    }

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn glfwInitHint(hint: c_int, value: c_int);
        fn glfwGetProcAddress(procname: *const c_char) -> *const c_void;
    }

    #[cfg(windows)]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *const c_void;
    }

    #[cfg(windows)]
    #[link(name = "opengl32")]
    unsafe extern "system" {
        fn wglGetProcAddress(name: *const c_char) -> *const c_void;
    }

    pub fn create_context(
        api: GraphicsApi,
        allow_software: bool,
        _es_minor: i32,
    ) -> Result<GlContext, (String, String)> {
        unsafe {
            let opened = if !ffi::IsWindowReady() {
                ffi::SetTraceLogLevel(ffi::TraceLogLevel::LOG_NONE as i32);
                #[cfg(target_os = "macos")]
                {
                    // GLFW_COCOA_MENUBAR = 0: no Dock icon, never foreground.
                    glfwInitHint(0x0005_1002, 0);
                }
                ffi::SetConfigFlags(F::FLAG_WINDOW_HIDDEN as u32);
                ffi::InitWindow(64, 64, c"gpu-bench-worker".as_ptr());
                if !ffi::IsWindowReady() {
                    return Err((
                        "could not initialize hidden OpenGL 3.3 worker context".into(),
                        "无法初始化隐藏 OpenGL 3.3 工作上下文".into(),
                    ));
                }
                true
            } else {
                false
            };

            #[cfg(target_os = "macos")]
            let gl_handle = libc::dlopen(
                c"/System/Library/Frameworks/OpenGL.framework/OpenGL".as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            );

            #[cfg(windows)]
            let opengl32 = LoadLibraryA(c"opengl32.dll".as_ptr());

            let guard = DesktopGlGuard {
                opened,
                #[cfg(target_os = "macos")]
                gl_handle,
                #[cfg(windows)]
                opengl32,
            };

            let load: GetProc = Box::new(move |name| {
                #[cfg(target_os = "macos")]
                {
                    let p = glfwGetProcAddress(name.as_ptr());
                    if !p.is_null() {
                        return p;
                    }
                    if !gl_handle.is_null() {
                        return libc::dlsym(gl_handle, name.as_ptr()) as *const c_void;
                    }
                    std::ptr::null()
                }
                #[cfg(windows)]
                {
                    let p = wglGetProcAddress(name.as_ptr());
                    let pi = p as isize;
                    if pi != 0 && pi != 1 && pi != 2 && pi != 3 && pi != -1 {
                        return p;
                    }
                    if !opengl32.is_null() {
                        return GetProcAddress(opengl32, name.as_ptr());
                    }
                    std::ptr::null()
                }
            });
            let gl = GlFns::load_with(&load).map_err(|e| (e.clone(), e))?;

            let vendor = gl.string(GL_VENDOR);
            let renderer = gl.string(GL_RENDERER);
            let version = gl.string(GL_VERSION);
            let glsl_version = gl.string(GL_SHADING_LANGUAGE_VERSION);
            if renderer.is_empty() {
                return Err(("empty GL_RENDERER".into(), "未能读取到显卡渲染器名称".into()));
            }
            let software = check_software_policy(&renderer, allow_software)?;

            let mut default_vao = 0;
            if let (Some(gen), Some(bind)) = (gl.gen_vertex_arrays, gl.bind_vertex_array) {
                gen(1, &mut default_vao);
                bind(default_vao);
            }

            let dialect = if api == GraphicsApi::Gles2 { GlDialect::Gl33CompatEs2 } else { GlDialect::Gl33CompatEs3 };
            let core_exts = gl.extensions_core();
            let has_instancing = gl.draw_elements_instanced.is_some() && gl.vertex_attrib_divisor.is_some();
            let has_ext_copy_image =
                has_extension_token(&core_exts, "GL_ARB_copy_image") && gl.copy_image_sub_data.is_some();
            Ok(GlContext {
                gl,
                load,
                info: ApiInfo {
                    api,
                    dialect: dialect.label().into(),
                    api_version: None,
                    driver_vendor: vendor,
                    driver_renderer: renderer,
                    driver_version: version,
                    shader_version: glsl_version,
                    software_renderer: software,
                },
                dialect,
                has_instancing,
                has_oes_derivatives: true,
                has_packed_depth_stencil: true,
                has_ext_fbfetch: false,
                has_ext_fbfetch_non_coherent: false,
                has_ext_copy_image,
                has_ext_blend_func_extended: true,
                gl_version: (0, 0),
                extensions: String::new(),
                egl_extensions: String::new(),
                egl_version: (0, 0),
                default_vao,
                _guard: guard,
            })
        }
    }
}

// ============================================================================
// Platform 3: Web / Emscripten (In-Page WebGL 1 Context)
// ============================================================================

#[cfg(target_os = "emscripten")]
type PlatformGuard = ();

#[cfg(target_os = "emscripten")]
mod platform {
    use super::*;

    unsafe extern "C" {
        fn emscripten_GetProcAddress(name: *const c_char) -> *const c_void;
    }

    pub fn create_context(
        api: GraphicsApi,
        _allow_software: bool,
        _es_minor: i32,
    ) -> Result<GlContext, (String, String)> {
        if api != GraphicsApi::Gles2 {
            return Err((
                format!("{} is not available in WebGL 1 browser mode", api.label()),
                format!("WebGL 1 浏览器环境不支持 {}", api.label()),
            ));
        }
        let load: GetProc = Box::new(|name| unsafe { emscripten_GetProcAddress(name.as_ptr()) });
        let gl = GlFns::load_with(&load).map_err(|e| (e.clone(), e))?;
        let vendor = gl.string(GL_VENDOR);
        let renderer = gl.string(GL_RENDERER);
        let version = gl.string(GL_VERSION);
        let glsl_version = gl.string(GL_SHADING_LANGUAGE_VERSION);
        let exts = gl.string(GL_EXTENSIONS);
        let software = is_software_renderer(&renderer);
        let has_instancing = gl.draw_elements_instanced.is_some()
            && gl.vertex_attrib_divisor.is_some()
            && (exts.contains("ANGLE_instanced_arrays") || exts.contains("instanced_arrays"));
        let has_oes_derivatives = exts.contains("OES_standard_derivatives");
        let has_packed_depth_stencil = exts.contains("packed_depth_stencil");
        Ok(GlContext {
            gl,
            load,
            info: ApiInfo {
                api: GraphicsApi::Gles2,
                dialect: "es2".into(),
                api_version: None,
                driver_vendor: vendor,
                driver_renderer: renderer,
                driver_version: version,
                shader_version: glsl_version,
                software_renderer: software,
            },
            dialect: GlDialect::Es2,
            has_instancing,
            has_oes_derivatives,
            has_packed_depth_stencil,
            has_ext_fbfetch: false,
            has_ext_fbfetch_non_coherent: false,
            has_ext_copy_image: false,
            has_ext_blend_func_extended: false,
            gl_version: (0, 0),
            extensions: String::new(),
            egl_extensions: String::new(),
            egl_version: (0, 0),
            default_vao: 0,
            _guard: (),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions_of_webgl_are_found_under_their_gles_names() {
        let listed = "OES_element_index_uint WEBGL_compressed_texture_s3tc_srgb WEBGL_compressed_texture_etc1";
        assert_eq!(gles_names(listed), " GL_OES_compressed_ETC1_RGB8_texture");
        assert_eq!(gles_names("WEBGL_compressed_texture_s3tc"), " GL_EXT_texture_compression_s3tc");
        assert_eq!(gles_names("EXT_blend_minmax"), "");
    }
}
