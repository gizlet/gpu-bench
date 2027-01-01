//! G13 "API commands" in OpenGL (child module of `gles_work`): workloads around
//! commands that no other test uses. `cpu_ref_g13` knows what they draw.

use super::*;
use crate::cpu_ref_g13 as g13;
use std::ffi::CStr;

/// The address of a command that only one workload needs.
macro_rules! load {
    ($ctx:expr, $name:literal) => {{
        let p = ($ctx.load)(CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()).unwrap());
        if p.is_null() {
            return Err(format!("{}{} is missing", crate::cpu_ref_g12::CAP_PREFIX, $name));
        }
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            std::mem::transmute(p)
        }
    }};
}

/// Clip space from a pixel position `p`, for the end of a vertex shader.
macro_rules! place {
    ($z:literal) => {
        concat!("gl_Position = vec4(p.x / 320.0 - 1.0, p.y / 240.0 - 1.0, ", $z, ", 1.0);")
    };
}

pub(super) fn static_buffer(gl: &GlFns, target: GLenum, bytes: &[u8]) -> GLuint {
    let mut b = 0;
    unsafe {
        (gl.gen_buffers)(1, &mut b);
        (gl.bind_buffer)(target, b);
        (gl.buffer_data)(target, bytes.len() as GLsizeiptr, bytes.as_ptr().cast(), GL_STATIC_DRAW);
    }
    b
}

pub(super) fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn colors() -> Vec<[f32; 4]> {
    g13::cell_colors().iter().map(|&c| g13::unit(c)).collect()
}

// ---- api_commands: 768 draws, each with its own uniforms ----

const TURNED_VS: &str = concat!(
    "
ATTR vec2 aPos;
uniform ivec2 uCell;
uniform mat2 uTurn;
void main() {
    vec2 p = uTurn * aPos + vec2(uCell) * 20.0 + 10.0;
    ",
    place!("0.0"),
    "
}
"
);
const COLOR_FS: &str = "
uniform vec4 uColor;
void main() { FRAG = uColor; }
";

pub(super) struct ApiCommands {
    prog: GLuint,
    vbo: GLuint,
    u_cell: GLint,
    u_turn: GLint,
    u_color: GLint,
    uniform2i: unsafe extern "system" fn(GLint, GLint, GLint),
    uniform4f: unsafe extern "system" fn(GLint, GLfloat, GLfloat, GLfloat, GLfloat),
    uniform_matrix2fv: unsafe extern "system" fn(GLint, GLsizei, GLboolean, *const GLfloat),
    colors: Vec<[f32; 4]>,
}

impl ApiCommands {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{TURNED_VS}", sh::vs_header(ctx.dialect));
        let fs = format!("{}{COLOR_FS}", sh::fs_header(ctx.dialect));
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos")])?;
        Ok(Self {
            uniform2i: load!(ctx, "glUniform2i"),
            uniform4f: load!(ctx, "glUniform4f"),
            uniform_matrix2fv: load!(ctx, "glUniformMatrix2fv"),
            vbo: static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&g13::shape_vertices(0))),
            u_cell: gl.uloc(prog, c"uCell"),
            u_turn: gl.uloc(prog, c"uTurn"),
            u_color: gl.uloc(prog, c"uColor"),
            colors: colors(),
            prog,
        })
    }

    fn draw(&self, gl: &GlFns, shift: usize) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_SHORT, GL_FALSE, 4, std::ptr::null());
            for cell in 0..g13::CELLS {
                let [r, g, b, a] = self.colors[cell + shift];
                (self.uniform2i)(self.u_cell, cell as i32 % g13::COLS, cell as i32 / g13::COLS);
                (self.uniform_matrix2fv)(self.u_turn, 1, GL_FALSE, g13::turn(cell).as_ptr());
                (self.uniform4f)(self.u_color, r, g, b, a);
                (gl.draw_arrays)(GL_TRIANGLES, 0, 18);
            }
            (gl.disable_vertex_attrib_array)(0);
        }
    }
}

impl GlesWorkload for ApiCommands {
    fn per_pass(&self) -> f64 {
        g13::CELLS as f64 / 1e3
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, seq as usize % g13::SHIFTS);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- The others need at least OpenGL ES 3.0, which no browser build has ----

#[cfg(target_os = "emscripten")]
pub(super) fn create(_: &GlContext, id: FullTestId) -> Result<Box<dyn GlesWorkload>, String> {
    Err(format!("{}{} needs OpenGL ES 3", crate::cpu_ref_g12::CAP_PREFIX, id.key()))
}

#[cfg(not(target_os = "emscripten"))]
pub(super) use es3::create;

#[cfg(not(target_os = "emscripten"))]
mod es3 {
    use super::*;
    use crate::backend::gles_table::{Commands, GLsync, Nothing};
    use crate::cpu_ref_g12::CAP_PREFIX;
    use crate::result::LayerFormat;
    use std::ffi::CString;

    macro_rules! gl {
        ($c:expr, $name:ident($($arg:expr),* $(,)?)) => {
            match $c.$name {
                #[allow(clippy::macro_metavars_in_unsafe, unused_unsafe)]
                Some(f) => unsafe { f($($arg),*) },
                None => Nothing::NOTHING,
            }
        };
    }

    pub fn create(ctx: &GlContext, id: FullTestId) -> Result<Box<dyn GlesWorkload>, String> {
        let c = Commands::load(&*ctx.load);
        // What a context has to be, in OpenGL ES and on the desktop.
        let (es, desktop) = match id {
            FullTestId::TexLayerUpdate | FullTestId::QueryFence => ((3, 0), (3, 3)),
            FullTestId::ProgramPipeline => ((3, 1), (4, 1)),
            FullTestId::DrawIndirect => ((3, 1), (4, 0)),
            _ => ((3, 1), (3, 3)),
        };
        let need = if ctx.dialect.is_gl33() { desktop } else { es };
        if ctx.dialect.is_es2() || ctx.gl_version < need {
            let (have, name) = (ctx.gl_version, if ctx.dialect.is_gl33() { "OpenGL" } else { "OpenGL ES" });
            return Err(format!("{CAP_PREFIX}needs {name} {}.{}, not {}.{}", need.0, need.1, have.0, have.1));
        }
        Ok(match id {
            FullTestId::ProgramPipeline => Box::new(ProgramPipeline::new(ctx, c)?),
            FullTestId::TexLayerUpdate => Box::new(LayerUpdate::new(ctx, c)?),
            FullTestId::FboMsTexture => Box::new(SampleTexture::new(ctx, c)?),
            FullTestId::DrawIndirect => Box::new(DrawIndirect::new(ctx, c)?),
            FullTestId::QueryFence => Box::new(QueryFence::new(ctx, c)?),
            _ => return Err(format!("{} does not run on OpenGL", id.key())),
        })
    }

    /// Without these there is nothing to measure. A stub for a missing command
    /// gets past here, but its picture does not.
    fn need(c: &Commands, names: &[&str]) -> Result<(), String> {
        match names.iter().find(|n| !c.exists(n)) {
            Some(name) => Err(format!("{CAP_PREFIX}{name} is missing")),
            None => Ok(()),
        }
    }

    /// The header for shaders of OpenGL ES 3.1.
    fn header31(ctx: &GlContext) -> &'static str {
        match ctx.gl_version {
            v if !ctx.dialect.is_gl33() && v >= (3, 1) => {
                "#version 310 es\nprecision highp float;\nprecision highp int;\n"
            }
            v if ctx.dialect.is_gl33() && v >= (4, 1) => "#version 410 core\n",
            _ => sh::fs_es3_raw_header(ctx.dialect),
        }
    }

    fn compile(ctx: &GlContext, vs: &str, fs: &str, attribs: &[(u32, &str)]) -> Result<GLuint, String> {
        ctx.gl.compile_program(&format!("{}{vs}", header31(ctx)), &format!("{}{fs}", header31(ctx)), attribs)
    }

    /// A square with corners 0 and 1, as a strip.
    const UNIT: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    const SCREEN_VS: &str = "in vec2 aPos; void main() { gl_Position = vec4(aPos * 2.0 - 1.0, 0.0, 1.0); }";

    fn draw_unit(gl: &GlFns, vbo: GLuint) {
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
            (gl.disable_vertex_attrib_array)(0);
        }
    }

    // ---- program_pipeline ----

    struct ProgramPipeline {
        c: Commands,
        vs: [(GLuint, GLint); 4],
        fs: [(GLuint, GLint); 6],
        /// One for each pair of programs, and one whose programs change.
        fixed: Vec<GLuint>,
        changing: GLuint,
        vbo: GLuint,
        colors: Vec<[f32; 4]>,
    }

    impl ProgramPipeline {
        fn new(ctx: &GlContext, c: Commands) -> Result<Self, String> {
            let gl = &ctx.gl;
            need(
                &c,
                &[
                    "glCreateShaderProgramv",
                    "glGenProgramPipelines",
                    "glUseProgramStages",
                    "glBindProgramPipeline",
                    "glActiveShaderProgram",
                    "glProgramUniform2i",
                    "glProgramUniform4f",
                ],
            )?;
            let make = |kind: GLenum, body: String| -> Result<GLuint, String> {
                let source = CString::new(format!("{}{body}", header31(ctx))).unwrap();
                let prog = gl!(c, glCreateShaderProgramv(kind, 1, &source.as_ptr()));
                let mut ok = 0;
                unsafe { (gl.get_programiv)(prog, GL_LINK_STATUS, &mut ok) };
                if prog == 0 || ok == 0 {
                    let mut log = [0u8; 512];
                    unsafe { (gl.get_program_info_log)(prog, 512, &mut 0, log.as_mut_ptr().cast()) };
                    let log = String::from_utf8_lossy(&log).trim_end_matches('\0').trim().to_string();
                    return Err(format!("glCreateShaderProgramv failed: {log}"));
                }
                Ok(prog)
            };
            // On desktop the position has to be declared again.
            let position = if ctx.dialect.is_gl33() { "out gl_PerVertex { vec4 gl_Position; };\n" } else { "" };
            let (mut vs, mut fs) = ([(0, 0); 4], [(0, 0); 6]);
            for (at, [x0, y0, x1, y1]) in vs.iter_mut().zip(g13::PIPELINE_RECTS) {
                let place = place!("0.0");
                let body = format!(
                    "{position}layout(location = 0) in vec2 aPos;
uniform ivec2 uCell;
void main() {{
    vec2 p = mix(vec2({x0}.0, {y0}.0), vec2({x1}.0, {y1}.0), aPos) + vec2(uCell) * 20.0;
    {place}
}}"
                );
                let prog = make(GL_VERTEX_SHADER, body)?;
                *at = (prog, gl.uloc(prog, c"uCell"));
            }
            for (at, pattern) in fs.iter_mut().zip(g13::PIPELINE_PATTERNS) {
                let body = format!(
                    "uniform vec4 uColor;
layout(location = 0) out vec4 color;
void main() {{
    ivec2 p = ivec2(gl_FragCoord.xy);
    color = {pattern} ? uColor : uColor.gbra;
}}"
                );
                let prog = make(GL_FRAGMENT_SHADER, body)?;
                *at = (prog, gl.uloc(prog, c"uColor"));
            }
            let mut fixed = vec![0; 25];
            gl!(c, glGenProgramPipelines(25, fixed.as_mut_ptr()));
            let changing = fixed.pop().unwrap();
            for (i, &pipe) in fixed.iter().enumerate() {
                gl!(c, glUseProgramStages(pipe, 1, vs[i / 6].0)); // GL_VERTEX_SHADER_BIT
                gl!(c, glUseProgramStages(pipe, 2, fs[i % 6].0)); // GL_FRAGMENT_SHADER_BIT
            }
            let vbo = static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&UNIT));
            Ok(Self { c, vs, fs, fixed, changing, vbo, colors: colors() })
        }

        fn draw(&self, gl: &GlFns, shift: usize) {
            let c = &self.c;
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
            unsafe {
                (gl.use_program)(0);
                (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
                (gl.enable_vertex_attrib_array)(0);
                (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            }
            for cell in 0..g13::CELLS {
                let (x, y) = (cell as i32 % g13::COLS, cell as i32 / g13::COLS);
                let (v, f) = g13::pipeline_programs(cell);
                let ((vs, u_cell), (fs, u_color), color) = (self.vs[v], self.fs[f], self.colors[cell + shift]);
                gl!(c, glProgramUniform2i(vs, u_cell, x, y));
                if y % 2 == 0 {
                    // A pipeline that was made before, and a uniform of a named program.
                    gl!(c, glBindProgramPipeline(self.fixed[v * 6 + f]));
                    gl!(c, glProgramUniform4f(fs, u_color, color[0], color[1], color[2], color[3]));
                } else {
                    // A pipeline that gets other programs, and a uniform of its active one.
                    gl!(c, glBindProgramPipeline(self.changing));
                    gl!(c, glUseProgramStages(self.changing, 1, vs));
                    gl!(c, glUseProgramStages(self.changing, 2, fs));
                    gl!(c, glActiveShaderProgram(self.changing, fs));
                    unsafe { (gl.uniform4fv)(u_color, 1, color.as_ptr()) };
                }
                unsafe { (gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4) };
            }
            gl!(c, glBindProgramPipeline(0));
            unsafe { (gl.disable_vertex_attrib_array)(0) };
        }
    }

    impl GlesWorkload for ProgramPipeline {
        fn per_pass(&self) -> f64 {
            g13::CELLS as f64 / 1e3
        }
        fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
            self.draw(&ctx.gl, seq as usize % g13::SHIFTS);
        }
        fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
            self.draw(&ctx.gl, 0);
            Vec::new()
        }
        fn destroy(&mut self, gl: &GlFns) {
            gl!(self.c, glDeleteProgramPipelines(24, self.fixed.as_ptr()));
            gl!(self.c, glDeleteProgramPipelines(1, &self.changing));
            for (prog, _) in self.vs.iter().chain(&self.fs) {
                unsafe { (gl.delete_program)(*prog) };
            }
            unsafe { (gl.delete_buffers)(1, &self.vbo) };
        }
    }

    // ---- tex_layer_update ----

    const LAYERS_FS: &str = "
uniform sampler2DArray uUploaded;
uniform sampler2DArray uCleared;
uniform sampler2DArray uCopied;
out vec4 color;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int tile = p.y / 120 * 5 + p.x / 128;
    ivec2 q = ivec2(p.x % 128, p.y % 120);
    if (tile < 16) color = texelFetch(uUploaded, ivec3(q.x, q.y + tile / 8 * 8, tile % 8), 0);
    else if (tile < 18) color = texelFetch(uCleared, ivec3(q, tile - 16), 0);
    else color = texelFetch(uCopied, ivec3(q, tile - 18), 0);
}
";

    struct LayerUpdate {
        c: Commands,
        etc2: bool,
        prog: GLuint,
        /// Uploaded, cleared and copied layers.
        tex: [GLuint; 3],
        fbo: GLuint,
        vbo: GLuint,
    }

    impl LayerUpdate {
        fn new(ctx: &GlContext, c: Commands) -> Result<Self, String> {
            let gl = &ctx.gl;
            need(&c, &["glTexImage3D", "glFramebufferTextureLayer", "glCopyTexSubImage3D"])?;
            // Every OpenGL ES 3 has ETC2, and desktop OpenGL since 4.3.
            let etc2 = !ctx.dialect.is_gl33() || ctx.gl_version >= (4, 3);
            need(
                &c,
                if etc2 { &["glCompressedTexImage3D", "glCompressedTexSubImage3D"] } else { &["glTexSubImage3D"] },
            )?;
            let vs = format!("{}{SCREEN_VS}", sh::vs_es3_raw_header(ctx.dialect));
            let fs = format!("{}{LAYERS_FS}", sh::fs_es3_raw_header(ctx.dialect));
            let prog = gl.compile_program(&vs, &fs, &[(0, "aPos")])?;
            let (mut tex, mut fbo) = ([0; 3], 0);
            let (array, size) = (GL_TEXTURE_2D_ARRAY, g13::LAYER as GLsizei);
            unsafe {
                (gl.gen_textures)(3, tex.as_mut_ptr());
                (gl.gen_framebuffers)(1, &mut fbo);
                (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
                (gl.use_program)(prog);
                for (unit, name) in [c"uUploaded", c"uCleared", c"uCopied"].iter().enumerate() {
                    (gl.uniform1i)(gl.uloc(prog, name), unit as GLint);
                }
            }
            for (i, &tex) in tex.iter().enumerate() {
                unsafe {
                    (gl.bind_texture)(array, tex);
                    (gl.tex_parameteri)(array, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                    (gl.tex_parameteri)(array, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
                }
                let layers = if i == 0 { g13::UPLOADED_LAYERS as GLsizei } else { 2 };
                if i == 0 && etc2 {
                    let zeros = vec![0u8; g13::LAYER * g13::LAYER / 2 * g13::UPLOADED_LAYERS];
                    let (format, len) = (GL_COMPRESSED_RGB8_ETC2, zeros.len() as GLsizei);
                    gl!(c, glCompressedTexImage3D(array, 0, format, size, size, layers, 0, len, zeros.as_ptr().cast()));
                } else {
                    let (rgba, byte, format) = (GL_RGBA, GL_UNSIGNED_BYTE, GL_RGBA8 as GLint);
                    gl!(c, glTexImage3D(array, 0, format, size, size, layers, 0, rgba, byte, std::ptr::null()));
                }
            }
            let vbo = static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&UNIT));
            Ok(Self { c, etc2, prog, tex, fbo, vbo })
        }

        /// Replaces a square of one of the uploaded layers.
        fn upload(&self, layer: usize, version: usize, at: [usize; 2], size: usize) {
            let data = g13::layer_data(self.etc2, layer, version, at, size);
            let (array, layer, len) = (GL_TEXTURE_2D_ARRAY, layer as GLint, data.len() as GLsizei);
            let ([x, y], size) = (at.map(|v| v as GLint), size as GLsizei);
            let data = data.as_ptr().cast();
            if self.etc2 {
                let format = GL_COMPRESSED_RGB8_ETC2;
                gl!(self.c, glCompressedTexSubImage3D(array, 0, x, y, layer, size, size, 1, format, len, data));
            } else {
                let (rgba, byte) = (GL_RGBA, GL_UNSIGNED_BYTE);
                gl!(self.c, glTexSubImage3D(array, 0, x, y, layer, size, size, 1, rgba, byte, data));
            }
        }

        fn draw(&self, gl: &GlFns, target_fbo: GLuint, pass: usize, probe: bool) {
            let (c, array) = (&self.c, GL_TEXTURE_2D_ARRAY);
            unsafe {
                (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
                (gl.active_texture)(GL_TEXTURE0);
                (gl.bind_texture)(array, self.tex[0]);
            }
            for layer in 0..g13::UPLOADED_LAYERS {
                if probe {
                    self.upload(layer, 0, [0, 0], g13::LAYER);
                }
                self.upload(layer, pass + 1, g13::layer_tile(layer, pass), g13::TILE);
            }
            // Clear a layer, then copy one half of it to each of two others.
            let (size, half) = (g13::LAYER as GLint, g13::LAYER as GLint / 2);
            unsafe {
                (gl.bind_texture)(array, self.tex[2]);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
                (gl.viewport)(0, 0, size, size);
            }
            for (i, [r, g, b]) in g13::layer_clears(pass).into_iter().enumerate() {
                let (fb, layer) = (GL_FRAMEBUFFER, i as GLint);
                gl!(c, glFramebufferTextureLayer(fb, GL_COLOR_ATTACHMENT0, self.tex[1], 0, layer));
                clear_rgba(gl, [r, g, b, 255], GL_COLOR_BUFFER_BIT);
                let (x, y) = (layer * half, (1 - layer) * half);
                gl!(c, glCopyTexSubImage3D(array, 0, x, 0, 0, x, 0, half, size));
                gl!(c, glCopyTexSubImage3D(array, 0, 0, y, 1, 0, y, size, half));
            }
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
                (gl.viewport)(0, 0, W, H);
                (gl.use_program)(self.prog);
                for (unit, &tex) in self.tex.iter().enumerate() {
                    (gl.active_texture)(GL_TEXTURE0 + unit as GLenum);
                    (gl.bind_texture)(array, tex);
                }
                (gl.active_texture)(GL_TEXTURE0);
            }
            draw_unit(gl, self.vbo);
        }
    }

    impl GlesWorkload for LayerUpdate {
        fn hw_route(&self) -> Option<HwRoute> {
            let layers = if self.etc2 { LayerFormat::Etc2Rgb8 } else { LayerFormat::Rgba8 };
            Some(HwRoute { layers: Some(layers), ..HwRoute::default() })
        }
        fn per_pass(&self) -> f64 {
            g13::layers_mtexels()
        }
        fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
            self.draw(&ctx.gl, target_fbo, seq as usize % 64, false);
        }
        fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
            self.draw(&ctx.gl, target_fbo, 0, true);
            Vec::new()
        }
        fn destroy(&mut self, gl: &GlFns) {
            unsafe {
                (gl.delete_program)(self.prog);
                (gl.delete_textures)(3, self.tex.as_ptr());
                (gl.delete_framebuffers)(1, &self.fbo);
                (gl.delete_buffers)(1, &self.vbo);
            }
        }
    }

    // ---- fbo_ms_texture ----

    const SAMPLE_FS: &str = "
uniform int uSample;
uniform int uPhase;
out vec4 color;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) + ivec2(uPhase, 0);
    int s = uSample;
    ivec3 c = ivec3((p.x >> (2 + s)) * 8, (p.y >> 2) * 8 * (s + 1), ((p.x + p.y) >> (1 + s)) * 8) & ivec3(0xF8);
    color = vec4(vec3(c) / 255.0, 1.0);
}
";
    const MIX_FS: &str = "
uniform highp sampler2DMS uSamples;
out vec4 color;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 sum = texelFetch(uSamples, p, 0).rgb * 0.125 + texelFetch(uSamples, p, 1).rgb * 0.25;
    sum += texelFetch(uSamples, p, 2).rgb * 0.375 + texelFetch(uSamples, p, 3).rgb * 0.25;
    color = vec4(sum, 1.0);
}
";
    const TEXTURE_2D_MULTISAMPLE: GLenum = 0x9100;
    const SAMPLE_MASK: GLenum = 0x8E51;

    struct SampleTexture {
        c: Commands,
        write: GLuint,
        u_sample: GLint,
        u_phase: GLint,
        mix: GLuint,
        tex: GLuint,
        fbo: GLuint,
        vbo: GLuint,
    }

    impl SampleTexture {
        fn new(ctx: &GlContext, c: Commands) -> Result<Self, String> {
            let gl = &ctx.gl;
            need(&c, &["glSampleMaski"])?;
            let write = compile(ctx, SCREEN_VS, SAMPLE_FS, &[(0, "aPos")])?;
            let mix = compile(ctx, SCREEN_VS, MIX_FS, &[(0, "aPos")])?;
            let (target, mut tex, mut fbo) = (TEXTURE_2D_MULTISAMPLE, 0, 0);
            unsafe {
                (gl.gen_textures)(1, &mut tex);
                (gl.bind_texture)(target, tex);
            }
            if ctx.dialect.is_gl33() && ctx.gl_version < (4, 3) {
                // The same without the promise that the texture stays as it is.
                let image: unsafe extern "system" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean) =
                    load!(ctx, "glTexImage2DMultisample");
                unsafe { image(target, 4, GL_RGBA8, W, H, GL_TRUE) };
            } else {
                need(&c, &["glTexStorage2DMultisample"])?;
                gl!(c, glTexStorage2DMultisample(target, 4, GL_RGBA8, W, H, GL_TRUE));
            }
            let status = unsafe {
                (gl.gen_framebuffers)(1, &mut fbo);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, tex, 0);
                let status = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                status
            };
            if status != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!("the framebuffer with a multisample texture is incomplete (0x{status:x})"));
            }
            Ok(Self {
                c,
                u_sample: gl.uloc(write, c"uSample"),
                u_phase: gl.uloc(write, c"uPhase"),
                write,
                mix,
                tex,
                fbo,
                vbo: static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&UNIT)),
            })
        }

        fn draw(&self, gl: &GlFns, target_fbo: GLuint, phase: GLint) {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
                (gl.viewport)(0, 0, W, H);
                clear_rgba(gl, [0; 4], GL_COLOR_BUFFER_BIT);
                (gl.enable)(SAMPLE_MASK);
                (gl.use_program)(self.write);
                (gl.uniform1i)(self.u_phase, phase);
                for sample in 0..4 {
                    gl!(self.c, glSampleMaski(0, 1 << sample));
                    (gl.uniform1i)(self.u_sample, sample);
                    draw_unit(gl, self.vbo);
                }
                gl!(self.c, glSampleMaski(0, !0));
                (gl.disable)(SAMPLE_MASK);

                (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
                (gl.use_program)(self.mix);
                (gl.active_texture)(GL_TEXTURE0);
                (gl.bind_texture)(TEXTURE_2D_MULTISAMPLE, self.tex);
                draw_unit(gl, self.vbo);
            }
        }
    }

    impl GlesWorkload for SampleTexture {
        fn hw_route(&self) -> Option<HwRoute> {
            Some(HwRoute { samples: Some(4), ..HwRoute::default() })
        }
        fn per_pass(&self) -> f64 {
            f64::from(W * H) / 1e6
        }
        fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
            self.draw(&ctx.gl, target_fbo, (seq % 64) as GLint);
        }
        fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
            self.draw(&ctx.gl, target_fbo, 0);
            Vec::new()
        }
        fn destroy(&mut self, gl: &GlFns) {
            unsafe {
                (gl.delete_program)(self.write);
                (gl.delete_program)(self.mix);
                (gl.delete_textures)(1, &self.tex);
                (gl.delete_framebuffers)(1, &self.fbo);
                (gl.delete_buffers)(1, &self.vbo);
            }
        }
    }

    // ---- draw_indirect ----

    const INSTANCE_VS: &str = concat!(
        "
in vec2 aPos;
in ivec2 aCell;
in vec4 aColor;
uniform vec4 uTint;
flat out vec4 vColor;
void main() {
    vec2 p = aPos + vec2(aCell) * 20.0 + 10.0;
    vColor = aColor * uTint;
    ",
        place!("0.0"),
        "
}
"
    );
    const FLAT_FS: &str = "flat in vec4 vColor; out vec4 color; void main() { color = vColor; }";
    const DRAW_INDIRECT_BUFFER: GLenum = 0x8F3F;

    struct DrawIndirect {
        c: Commands,
        prog: GLuint,
        u_tint: GLint,
        vao: GLuint,
        default_vao: GLuint,
        /// Vertices, instances, indices and arguments.
        buffers: [GLuint; 4],
        /// Whether formats and buffers of vertices can be set apart.
        bindings: bool,
    }

    impl DrawIndirect {
        fn new(ctx: &GlContext, c: Commands) -> Result<Self, String> {
            let gl = &ctx.gl;
            need(&c, &["glGenVertexArrays", "glBindVertexArray", "glDrawArraysIndirect", "glDrawElementsIndirect"])?;
            let bindings = !ctx.dialect.is_gl33() || ctx.gl_version >= (4, 3);
            if bindings {
                need(
                    &c,
                    &[
                        "glVertexAttribFormat",
                        "glVertexAttribIFormat",
                        "glVertexAttribBinding",
                        "glBindVertexBuffer",
                        "glVertexBindingDivisor",
                    ],
                )?;
            }
            let prog = compile(ctx, INSTANCE_VS, FLAT_FS, &[(0, "aPos"), (1, "aCell"), (2, "aColor")])?;
            let mut vao = 0;
            gl!(c, glGenVertexArrays(1, &mut vao));
            gl!(c, glBindVertexArray(vao));
            let vertices: Vec<[i16; 2]> = (0..4).flat_map(g13::shape_vertices).collect();
            let buffers = [
                static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&vertices)),
                static_buffer(gl, GL_ARRAY_BUFFER, &g13::indirect_instances()),
                static_buffer(gl, GL_ELEMENT_ARRAY_BUFFER, bytes_of(&g13::indirect_indices())),
                static_buffer(gl, DRAW_INDIRECT_BUFFER, bytes_of(&g13::indirect_arguments())),
            ];
            if bindings {
                gl!(c, glVertexAttribFormat(0, 2, GL_SHORT, GL_FALSE, 0));
                gl!(c, glVertexAttribIFormat(1, 2, GL_SHORT, 0));
                gl!(c, glVertexAttribFormat(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, 4));
                for (attrib, binding) in [(0, 0), (1, 1), (2, 1)] {
                    gl!(c, glVertexAttribBinding(attrib, binding));
                }
                gl!(c, glBindVertexBuffer(0, buffers[0], 0, 4));
                gl!(c, glVertexBindingDivisor(1, 1));
            } else {
                unsafe {
                    (gl.bind_buffer)(GL_ARRAY_BUFFER, buffers[0]);
                    (gl.vertex_attrib_pointer)(0, 2, GL_SHORT, GL_FALSE, 4, std::ptr::null());
                }
                gl!(c, glVertexAttribDivisor(1, 1));
                gl!(c, glVertexAttribDivisor(2, 1));
            }
            for attrib in 0..3 {
                unsafe { (gl.enable_vertex_attrib_array)(attrib) };
            }
            gl!(c, glBindVertexArray(ctx.default_vao));
            let u_tint = gl.uloc(prog, c"uTint");
            Ok(Self { c, u_tint, prog, vao, default_vao: ctx.default_vao, buffers, bindings })
        }

        fn draw(&self, gl: &GlFns, tint: f32) {
            let c = &self.c;
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
            unsafe {
                (gl.use_program)(self.prog);
                (gl.uniform4fv)(self.u_tint, 1, [tint, tint, tint, 1.0].as_ptr());
                (gl.bind_buffer)(DRAW_INDIRECT_BUFFER, self.buffers[3]);
            }
            gl!(c, glBindVertexArray(self.vao));
            if !self.bindings {
                unsafe { (gl.bind_buffer)(GL_ARRAY_BUFFER, self.buffers[1]) };
            }
            for draw in 0..g13::INDIRECT_DRAWS {
                // Two instances of eight bytes for each draw.
                let from = draw * 16;
                if self.bindings {
                    gl!(c, glBindVertexBuffer(1, self.buffers[1], from as GLintptr, 8));
                } else {
                    let color = (from + 4) as *const c_void;
                    gl!(c, glVertexAttribIPointer(1, 2, GL_SHORT, 8, from as *const c_void));
                    unsafe { (gl.vertex_attrib_pointer)(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, 8, color) };
                }
                let indexed = draw % 2 == 1;
                let at = g13::indirect_offset(g13::indirect_shape(draw), indexed) as *const c_void;
                if indexed {
                    gl!(c, glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, at));
                } else {
                    gl!(c, glDrawArraysIndirect(GL_TRIANGLES, at));
                }
            }
            gl!(c, glBindVertexArray(self.default_vao));
            unsafe { (gl.bind_buffer)(DRAW_INDIRECT_BUFFER, 0) };
        }
    }

    impl GlesWorkload for DrawIndirect {
        fn per_pass(&self) -> f64 {
            g13::INDIRECT_DRAWS as f64 / 1e3
        }
        fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
            self.draw(&ctx.gl, 1.0 - (seq % 16) as f32 / 32.0);
        }
        fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
            self.draw(&ctx.gl, 1.0);
            Vec::new()
        }
        fn destroy(&mut self, gl: &GlFns) {
            gl!(self.c, glDeleteVertexArrays(1, &self.vao));
            unsafe {
                (gl.delete_program)(self.prog);
                (gl.delete_buffers)(4, self.buffers.as_ptr());
            }
        }
    }

    // ---- query_fence ----

    const QUAD_VS: &str = concat!(
        "
in vec2 aPos;
in vec4 aColor;
uniform float uZ;
flat out vec4 vColor;
void main() {
    vec2 p = aPos;
    vColor = aColor;
    ",
        place!("uZ"),
        "
}
"
    );
    const ANY_SAMPLES_PASSED: GLenum = 0x8C2F;
    const QUERY_RESULT: GLenum = 0x8866;
    /// How many passes may be under way before one of them is waited for.
    const UNDER_WAY: usize = 4;

    /// Two bytes for each coordinate, then the color.
    type Vertex = ([i16; 2], [u8; 4]);

    fn quad(out: &mut Vec<Vertex>, cell: usize, [x0, y0, x1, y1]: [i32; 4], [r, g, b]: [u8; 3]) {
        let x = cell as i32 % g13::QUERY_COLS * g13::QUERY_CELL[0];
        let y = cell as i32 / g13::QUERY_COLS * g13::QUERY_CELL[1];
        for (px, py) in [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)] {
            out.push(([(x + px) as i16, (y + py) as i16], [r, g, b, 255]));
        }
    }

    struct QueryFence {
        c: Commands,
        prog: GLuint,
        u_z: GLint,
        /// What may hide the queries, and then a rectangle for each of them.
        scene: GLuint,
        covers: GLsizei,
        /// Rectangles in the colors of the results, for every pass under way.
        shown: GLuint,
        queries: Vec<GLuint>,
        fences: [GLsync; UNDER_WAY],
    }

    impl QueryFence {
        /// Bytes of the rectangles for the results of one pass.
        const SHOWN: usize = g13::QUERIES * 6 * 8;

        fn new(ctx: &GlContext, c: Commands) -> Result<Self, String> {
            let gl = &ctx.gl;
            need(
                &c,
                &[
                    "glGenQueries",
                    "glBeginQuery",
                    "glEndQuery",
                    "glGetQueryObjectuiv",
                    "glFenceSync",
                    "glClientWaitSync",
                    "glMapBufferRange",
                    "glUnmapBuffer",
                ],
            )?;
            let vs = format!("{}{QUAD_VS}", sh::vs_es3_raw_header(ctx.dialect));
            let fs = format!("{}{FLAT_FS}", sh::fs_es3_raw_header(ctx.dialect));
            let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])?;
            let mut scene = Vec::new();
            for cell in (0..g13::QUERIES).filter(|&cell| g13::query_covered(cell)) {
                quad(&mut scene, cell, g13::QUERY_COVER, g13::QUERY_COVER_COLOR);
            }
            let covers = scene.len() as GLsizei;
            for cell in 0..g13::QUERIES {
                quad(&mut scene, cell, g13::QUERY_RECT, g13::cell_colors()[cell]);
            }
            let mut queries = vec![0; g13::QUERIES * UNDER_WAY];
            gl!(c, glGenQueries(queries.len() as GLsizei, queries.as_mut_ptr()));
            Ok(Self {
                c,
                u_z: gl.uloc(prog, c"uZ"),
                prog,
                scene: static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&scene)),
                covers,
                shown: static_buffer(gl, GL_ARRAY_BUFFER, &vec![0; Self::SHOWN * UNDER_WAY]),
                queries,
                fences: [std::ptr::null_mut(); UNDER_WAY],
            })
        }

        /// Draws from a buffer with positions and colors.
        fn bind(&self, gl: &GlFns, buffer: GLuint) {
            unsafe {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, buffer);
                (gl.vertex_attrib_pointer)(0, 2, GL_SHORT, GL_FALSE, 8, std::ptr::null());
                (gl.vertex_attrib_pointer)(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 8, 4 as *const c_void);
            }
        }

        /// Waits until the GPU is done with everything that belongs to a slot.
        fn wait(&mut self, slot: usize) {
            let fence = std::mem::replace(&mut self.fences[slot], std::ptr::null_mut());
            if !fence.is_null() {
                gl!(self.c, glClientWaitSync(fence, 1, 5_000_000_000)); // GL_SYNC_FLUSH_COMMANDS_BIT
                gl!(self.c, glDeleteSync(fence));
            }
        }

        /// Writes the results of a slot as rectangles that nothing guards but its fence.
        fn show_results(&self, gl: &GlFns, slot: usize) {
            let mut out: Vec<Vertex> = Vec::with_capacity(g13::QUERIES * 6);
            for (cell, &query) in self.queries[slot * g13::QUERIES..][..g13::QUERIES].iter().enumerate() {
                let mut seen = 0;
                gl!(self.c, glGetQueryObjectuiv(query, QUERY_RESULT, &mut seen));
                quad(&mut out, cell, g13::QUERY_RESULT, if seen != 0 { g13::QUERY_SEEN } else { g13::QUERY_HIDDEN });
            }
            let unsynchronized = GL_MAP_WRITE_BIT | 0x0004 | 0x0020; // invalidates the range
            let (target, at) = (GL_ARRAY_BUFFER, slot * Self::SHOWN);
            unsafe { (gl.bind_buffer)(target, self.shown) };
            let p = gl!(self.c, glMapBufferRange(target, at as GLintptr, Self::SHOWN as GLsizeiptr, unsynchronized));
            if !p.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(out.as_ptr().cast(), p.cast::<u8>(), Self::SHOWN) };
                gl!(self.c, glUnmapBuffer(target));
            }
        }

        fn draw(&mut self, gl: &GlFns, slot: usize, probe: bool) {
            // The slot still has the queries of an earlier pass. Their results are due now.
            let old = !self.fences[slot].is_null();
            self.wait(slot);
            if old && !probe {
                self.show_results(gl, slot);
            }
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            unsafe {
                (gl.enable)(GL_DEPTH_TEST);
                (gl.depth_func)(GL_LESS);
                (gl.use_program)(self.prog);
                (gl.enable_vertex_attrib_array)(0);
                (gl.enable_vertex_attrib_array)(1);
                self.bind(gl, self.scene);
                (gl.uniform1f)(self.u_z, -0.5);
                (gl.draw_arrays)(GL_TRIANGLES, 0, self.covers);
                (gl.uniform1f)(self.u_z, 0.0);
                for (cell, &query) in self.queries[slot * g13::QUERIES..][..g13::QUERIES].iter().enumerate() {
                    gl!(self.c, glBeginQuery(ANY_SAMPLES_PASSED, query));
                    (gl.draw_arrays)(GL_TRIANGLES, self.covers + cell as GLint * 6, 6);
                    gl!(self.c, glEndQuery(ANY_SAMPLES_PASSED));
                }
                if probe {
                    self.show_results(gl, slot);
                }
                self.bind(gl, self.shown);
                (gl.draw_arrays)(GL_TRIANGLES, (slot * g13::QUERIES * 6) as GLint, g13::QUERIES as GLsizei * 6);
                (gl.disable_vertex_attrib_array)(0);
                (gl.disable_vertex_attrib_array)(1);
                (gl.disable)(GL_DEPTH_TEST);
            }
            self.fences[slot] = gl!(self.c, glFenceSync(0x9117, 0)); // GL_SYNC_GPU_COMMANDS_COMPLETE
        }
    }

    impl GlesWorkload for QueryFence {
        fn per_pass(&self) -> f64 {
            g13::QUERIES as f64 / 1e3
        }
        fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
            self.draw(&ctx.gl, seq as usize % UNDER_WAY, false);
        }
        fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
            self.draw(&ctx.gl, 0, true);
            Vec::new()
        }
        fn destroy(&mut self, gl: &GlFns) {
            (0..UNDER_WAY).for_each(|slot| self.wait(slot));
            gl!(self.c, glDeleteQueries(self.queries.len() as GLsizei, self.queries.as_ptr()));
            unsafe {
                (gl.delete_program)(self.prog);
                (gl.delete_buffers)(2, [self.scene, self.shown].as_ptr());
            }
        }
    }
}
