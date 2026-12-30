//! The 68 commands that OpenGL ES 3.1 adds.

use super::es2::{judge_bound, judge_gone, judge_is};
use super::es3::{contents, program3, READING};
use super::*;

pub(super) const PARTS: &[Part] = &[
    ("program pipelines", pipelines),
    ("uniforms of a named program", |s| super::es2::uniforms(s, true)),
    ("more uniforms of a named program", |s| super::es3::uniforms(s, true)),
    ("resources of a program", resources),
    ("vertex bindings", bindings),
    ("indirect draws", indirect),
    ("image units", images),
    ("compute", compute),
    ("levels of a texture", levels),
    ("sample masks", masks),
    ("textures with samples", samples),
    ("a framebuffer without attachments", empty_framebuffer),
];

const QUAD_VS: &str = "in vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }";

fn header(s: &Sweep) -> &'static str {
    match s.desktop {
        Some(v) if v >= 43 => "#version 430 core\n",
        Some(_) => "#version 410 core\n",
        None => "#version 310 es\nprecision highp float;\nprecision highp int;\n",
    }
}

fn indexed(s: &Sweep, what: GLenum, index: GLuint) -> GLint {
    let mut v = [UNSET; 4];
    gl!(s, glGetIntegeri_v(what, index, v.as_mut_ptr()));
    v[0]
}

fn pipelines(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (create, gen, bind) = ("glCreateShaderProgramv", "glGenProgramPipelines", "glBindProgramPipeline");
    let (is, stages, get) = ("glIsProgramPipeline", "glUseProgramStages", "glGetProgramPipelineiv");
    let (active, validate) = ("glActiveShaderProgram", "glValidateProgramPipeline");
    let (log, delete) = ("glGetProgramPipelineInfoLog", "glDeleteProgramPipelines");
    if !s.due(create) {
        return;
    }
    let make = |s: &Sweep, kind: GLenum, body: &str| {
        let source = CString::new(format!("{}{body}", header(s))).unwrap();
        gl!(s, glCreateShaderProgramv(kind, 1, &source.as_ptr()))
    };
    // On desktop the position has to be declared again. ES takes it as it is.
    let position = if s.desktop.is_some() { "out gl_PerVertex { vec4 gl_Position; };\n" } else { "" };
    let vs = make(s, GL_VERTEX_SHADER, &format!("{position}layout(location = 0) {QUAD_VS}"));
    let fs = "uniform vec4 uColor; layout(location = 0) out vec4 color; void main() { color = uColor; }";
    let fs = make(s, GL_FRAGMENT_SHADER, fs);
    let made = [vs, fs].map(|prog| {
        [GL_LINK_STATUS, 0x8258].map(|what| {
            let mut v = 0; // GL_PROGRAM_SEPARABLE is the second one
            unsafe { (gl.get_programiv)(prog, what, &mut v) };
            v
        })
    });
    s.quiet();
    s.judge(create, made == [[1, 1]; 2], || format!("programs {vs} and {fs}, linked and separable: {made:?}"));

    let mut p = [0u32; 2];
    gl!(s, glGenProgramPipelines(2, p.as_mut_ptr()));
    s.judge(gen, p[0] != 0 && p[1] != 0 && p[0] != p[1], || format!("names {p:?}"));
    if s.blocked(&[bind, is, stages, get, active, validate, log, delete], &[gen]) {
        return;
    }
    let before = gl!(s, glIsProgramPipeline(p[0]));
    unsafe { (gl.use_program)(0) }; // a program in use would win
    gl!(s, glBindProgramPipeline(p[0]));
    judge_bound(s, bind, 0x825A, p[0]);
    if s.blocked(&[is, stages, get, active, validate, log, delete], &[bind]) {
        return;
    }
    let after = gl!(s, glIsProgramPipeline(p[0]));
    judge_is(s, is, before, after);
    let info = |s: &Sweep, what: GLenum| {
        let mut v = [UNSET; 4];
        gl!(s, glGetProgramPipelineiv(p[0], what, v.as_mut_ptr()));
        v[0]
    };
    if !s.blocked(&[stages, get, active, validate], &[create]) {
        let color = gl.uloc(fs, c"uColor");
        unsafe {
            (gl.use_program)(fs);
            (gl.uniform4fv)(color, 1, GREEN_F.as_ptr());
            (gl.use_program)(0);
        }
        gl!(s, glUseProgramStages(p[0], 1, vs)); // GL_VERTEX_SHADER_BIT
        gl!(s, glUseProgramStages(p[0], 2, fs)); // GL_FRAGMENT_SHADER_BIT
        s.fill();
        let shown = s.pixel(8, 8);
        s.judge(stages, shown == GREEN, || wrong_pixel(shown, GREEN));
        if !s.blocked(&[get, active, validate], &[stages]) {
            let got = [info(s, GL_VERTEX_SHADER), info(s, GL_FRAGMENT_SHADER)];
            s.judge(get, got == [vs as GLint, fs as GLint], || format!("stages {got:?}, not {vs} and {fs}"));
            // With no program in use, glUniform goes to the one that is named here.
            gl!(s, glActiveShaderProgram(p[0], fs));
            unsafe { (gl.uniform4fv)(color, 1, BLUE_F.as_ptr()) };
            s.fill();
            let shown = s.pixel(8, 8);
            s.judge(active, shown == BLUE, || wrong_pixel(shown, BLUE));
        }
        if !s.blocked(&[validate], &[get]) {
            gl!(s, glValidateProgramPipeline(p[0]));
            let valid = info(s, 0x8B83);
            s.judge(validate, valid == 1, || format!("status {valid} for a pipeline that can run"));
        }
    }
    let (mut len, mut words) = (UNSET, [0u8; 128]);
    gl!(s, glGetProgramPipelineInfoLog(p[0], 128, &mut len, words.as_mut_ptr().cast()));
    s.judge(log, (0..128).contains(&len), || format!("a log of {len} characters"));
    gl!(s, glDeleteProgramPipelines(2, p.as_ptr()));
    judge_gone(s, delete, 0x825A);
    unsafe {
        (gl.use_program)(s.solid.prog);
        (gl.delete_program)(vs);
        (gl.delete_program)(fs);
    }
    s.quiet();
}

fn resources(s: &mut Sweep) {
    if !s.due("glGetProgramInterfaceiv") {
        return;
    }
    let Solid { prog, z, color } = s.solid;
    let uniform = 0x92E1; // GL_UNIFORM
    let mut count = [UNSET; 4];
    gl!(s, glGetProgramInterfaceiv(prog, uniform, 0x92F5, count.as_mut_ptr())); // GL_ACTIVE_RESOURCES
    s.judge("glGetProgramInterfaceiv", count[0] == 2, || format!("{} uniforms, not 2", count[0]));
    let index = [c"uColor", c"uZ", c"uNone"].map(|n| gl!(s, glGetProgramResourceIndex(prog, uniform, n.as_ptr())));
    let right = index[0] < 2 && index[1] < 2 && index[0] != index[1] && index[2] == GL_INVALID_INDEX;
    s.judge("glGetProgramResourceIndex", right, || format!("{index:?} for two uniforms and none"));
    let mut names = [0, 1].map(|i| {
        let (mut len, mut name) = (UNSET, [0u8; 32]);
        gl!(s, glGetProgramResourceName(prog, uniform, i, 32, &mut len, name.as_mut_ptr().cast()));
        text(&name)
    });
    names.sort();
    s.judge("glGetProgramResourceName", names == ["uColor", "uZ"], || format!("{names:?}"));
    let mut facts = [0, 1].map(|i| {
        let (questions, mut len, mut answers) = ([0x92FA, 0x930E], UNSET, [UNSET; 2]); // GL_TYPE, GL_LOCATION
        gl!(s, glGetProgramResourceiv(prog, uniform, i, 2, questions.as_ptr(), 2, &mut len, answers.as_mut_ptr()));
        answers
    });
    facts.sort();
    let want = [[GL_FLOAT as GLint, z], [0x8B52, color]];
    s.judge("glGetProgramResourceiv", facts == want, || format!("types and locations {facts:?}, not {want:?}"));
    let at = [c"uColor", c"uZ", c"uNone"].map(|n| gl!(s, glGetProgramResourceLocation(prog, uniform, n.as_ptr())));
    s.judge("glGetProgramResourceLocation", at == [color, z, -1], || format!("{at:?}, not {:?}", [color, z, -1]));
}

fn bindings(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = [
        "glVertexAttribFormat",
        "glVertexAttribIFormat",
        "glVertexAttribBinding",
        "glBindVertexBuffer",
        "glVertexBindingDivisor",
    ];
    if !s.due(names[0]) || s.blocked(&names, &["glGenVertexArrays", "glBindVertexArray"]) {
        return;
    }
    let vs = "in vec2 aPos; in vec4 aColor; in int aId; out vec4 vColor;
void main() {
    vColor = aId == 7 + gl_InstanceID ? aColor : vec4(1.0);
    gl_Position = vec4(aPos.x * 0.5 - 0.5 + float(gl_InstanceID), aPos.y, 0.0, 1.0);
}";
    let fs = "in vec4 vColor; out vec4 color; void main() { color = vColor; }";
    let prog = match program3(s, vs, fs, &[(0, "aPos"), (1, "aColor"), (2, "aId")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    // For each instance a number and a color, behind eight other bytes.
    let mut data = vec![9u8; 8];
    for (id, color) in [(7i32, GREEN), (8, BLUE)] {
        data.extend_from_slice(&id.to_ne_bytes());
        data.extend_from_slice(&color);
    }
    let buffer = s.make_buffer(GL_ARRAY_BUFFER, &data);
    let mut vao = 0;
    gl!(s, glGenVertexArrays(1, &mut vao));
    gl!(s, glBindVertexArray(vao));

    // Each command is judged by the state that it leaves.
    let attrib = |s: &Sweep, i: GLuint, what: GLenum| {
        let mut v = [UNSET; 4];
        gl!(s, glGetVertexAttribiv(i, what, v.as_mut_ptr()));
        v[0]
    };
    let (attribs, indices) = (s.fine("glGetVertexAttribiv"), s.fine("glGetIntegeri_v"));
    gl!(s, glVertexAttribFormat(0, 2, GL_FLOAT, GL_FALSE, 0));
    gl!(s, glVertexAttribFormat(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 4));
    let offset = attrib(s, 1, 0x82D5); // GL_VERTEX_ATTRIB_RELATIVE_OFFSET
    s.judge(names[0], offset == 4 || !attribs, || format!("offset {offset}, not 4"));
    gl!(s, glVertexAttribIFormat(2, 1, GL_INT, 0));
    let integer = attrib(s, 2, 0x88FD); // GL_VERTEX_ATTRIB_ARRAY_INTEGER
    s.judge(names[1], integer == 1 || !attribs, || "the attribute is no integer".into());
    for (i, at) in [(0, 0), (1, 5), (2, 5)] {
        gl!(s, glVertexAttribBinding(i, at));
    }
    let at = attrib(s, 1, 0x82D4); // GL_VERTEX_ATTRIB_BINDING
    s.judge(names[2], at == 5 || !attribs, || format!("binding {at}, not 5"));
    gl!(s, glBindVertexBuffer(0, s.quad, 0, 8));
    gl!(s, glBindVertexBuffer(5, buffer, 8, 8));
    let got = [0x82D7, 0x82D8].map(|q| indexed(s, q, 5)); // GL_VERTEX_BINDING_OFFSET, _STRIDE
    s.judge(names[3], got == [8, 8] || !indices, || format!("offset and stride are {got:?}, not [8, 8]"));
    gl!(s, glVertexBindingDivisor(5, 1));
    let divisor = indexed(s, 0x82D6, 5); // GL_VERTEX_BINDING_DIVISOR
    s.judge(names[4], divisor == 1 || !indices, || format!("divisor {divisor}, not 1"));

    // Together they draw one half for each instance.
    if names.iter().chain(&["glDrawArraysInstanced"]).all(|name| s.fine(name)) {
        unsafe {
            (0..3).for_each(|i| (gl.enable_vertex_attrib_array)(i));
            (gl.use_program)(prog);
        }
        gl!(s, glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 2));
        let (got, error) = ([s.pixel(3, 8), s.pixel(12, 8)], s.error());
        for name in names {
            s.judge(name, got == [GREEN, BLUE] && error == GL_NO_ERROR, || {
                format!("all five together show {got:?}, {}", error_name(error))
            });
        }
    }
    if let Some(bind) = gl.bind_vertex_array {
        unsafe { bind(s.ctx.default_vao) };
    }
    gl!(s, glDeleteVertexArrays(1, &vao));
    unsafe {
        (gl.delete_buffers)(1, &buffer);
        (gl.delete_program)(prog);
    }
}

fn indirect(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let target = 0x8F3F; // GL_DRAW_INDIRECT_BUFFER
    if !s.due("glDrawArraysIndirect") {
        return;
    }
    // Four other numbers, then the arguments of both draws.
    let arguments: [u32; 13] = [9, 9, 9, 9, 4, 1, 0, 0, 6, 1, 0, 0, 0];
    let b = [
        s.make_buffer(target, bytes_of(&arguments)),
        s.make_buffer(GL_ELEMENT_ARRAY_BUFFER, bytes_of(&[0u16, 1, 2, 2, 1, 3])),
    ];
    s.bind_quad();
    s.color(GREEN_F, 0.0);
    gl!(s, glDrawArraysIndirect(GL_TRIANGLE_STRIP, 16 as *const c_void));
    let p = s.pixel(8, 8);
    s.judge("glDrawArraysIndirect", p == GREEN, || wrong_pixel(p, GREEN));
    s.color(BLUE_F, 0.0);
    gl!(s, glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, 32 as *const c_void));
    let p = s.pixel(8, 8);
    s.judge("glDrawElementsIndirect", p == BLUE, || wrong_pixel(p, BLUE));
    unsafe {
        (gl.bind_buffer)(target, 0);
        (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
        (gl.delete_buffers)(2, b.as_ptr());
    }
}

/// An image unit remembers its texture, and whether it sees all layers.
fn images(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glBindImageTexture", "glGetBooleani_v"];
    if !s.due(names[0]) {
        // OpenGL before 4.2 has no image units, but a mask for each color buffer.
        let mut mask = [9 as GLboolean; 4];
        unsafe { (gl.color_mask)(1, 0, 1, 0) };
        gl!(s, glGetBooleani_v(0x0C23, 0, mask.as_mut_ptr())); // GL_COLOR_WRITEMASK
        unsafe { (gl.color_mask)(1, 1, 1, 1) };
        s.judge(names[1], mask == [1, 0, 1, 0], || format!("the color mask is {mask:?}, not [1, 0, 1, 0]"));
        return;
    }
    if s.blocked(&names, &["glTexStorage3D", "glGetIntegeri_v"]) {
        return;
    }
    let (target, mut tex) = (GL_TEXTURE_2D_ARRAY, 0);
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
    }
    gl!(s, glTexStorage3D(target, 1, GL_RGBA8, 4, 4, 2));
    gl!(s, glBindImageTexture(1, tex, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8));
    let got = [0x8F3A, 0x8F3E].map(|q| indexed(s, q, 1)); // GL_IMAGE_BINDING_NAME, _ACCESS
    let want = [tex as GLint, GL_WRITE_ONLY as GLint];
    s.judge(names[0], got == want, || format!("texture and access are {got:x?}, not {want:x?}"));
    if !s.blocked(&names[1..], &names[..1]) {
        let mut layered = [9 as GLboolean; 4];
        gl!(s, glGetBooleani_v(0x8F3C, 1, layered.as_mut_ptr())); // GL_IMAGE_BINDING_LAYERED
        s.judge(names[1], layered[0] == GL_TRUE, || format!("{} for a unit that sees all layers", layered[0]));
    }
    gl!(s, glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8));
    unsafe { (gl.delete_textures)(1, &tex) };
}

fn compute(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glDispatchCompute", "glDispatchComputeIndirect", "glMemoryBarrier", "glMemoryBarrierByRegion"];
    if s.due(names[3]) {
        gl!(s, glMemoryBarrierByRegion(GL_SHADER_STORAGE_BARRIER_BIT));
        s.judge(names[3], true, String::new);
        // Commands are nothing that a region of the framebuffer can wait for.
        gl!(s, glMemoryBarrierByRegion(0x40)); // GL_COMMAND_BARRIER_BIT
        s.judge_error(names[3], &[GL_INVALID_VALUE]);
    }
    gl!(s, glMemoryBarrier(0x200)); // GL_BUFFER_UPDATE_BARRIER_BIT
    s.judge(names[2], true, String::new);
    if !s.due(names[0]) || s.blocked(&names[..2], &["glBindBufferBase", READING[0], READING[1]]) {
        return;
    }
    let source = format!(
        "{}layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer Numbers {{ uint v[]; }};
void main() {{ v[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 3u + 1u; }}",
        header(s)
    );
    let prog = match gl.compile_compute_program(&source) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names[..2], &e),
    };
    let (storage, arguments) = (GL_SHADER_STORAGE_BUFFER, 0x90EE); // GL_DISPATCH_INDIRECT_BUFFER
    let groups = s.make_buffer(arguments, bytes_of(&[9u32, 3, 1, 1]));
    for (name, count) in [(names[0], 8), (names[1], 12)] {
        let numbers = s.make_buffer(storage, &[0; 64]);
        gl!(s, glBindBufferBase(storage, 0, numbers));
        unsafe { (gl.use_program)(prog) };
        if name == names[0] {
            gl!(s, glDispatchCompute(2, 1, 1));
        } else {
            gl!(s, glDispatchComputeIndirect(4));
        }
        gl!(s, glMemoryBarrier(0x200));
        unsafe { (gl.finish)() };
        let bytes = contents(s, storage, 0, 64);
        let got: Vec<u32> = bytes.as_chunks().0.iter().map(|c| u32::from_ne_bytes(*c)).collect();
        let want: Vec<u32> = (0..16).map(|i| if i < count { i * 3 + 1 } else { 0 }).collect();
        s.judge(name, got == want, || format!("the buffer has {got:?}, not {want:?}"));
        unsafe { (gl.delete_buffers)(1, &numbers) };
    }
    unsafe {
        (gl.use_program)(s.solid.prog);
        (gl.delete_buffers)(1, &groups);
        (gl.delete_program)(prog);
    }
}

fn level(s: &Sweep, target: GLenum, what: GLenum) -> (GLint, f32) {
    let (mut i, mut f) = ([UNSET; 4], [UNSET as f32; 4]);
    gl!(s, glGetTexLevelParameteriv(target, 0, what, i.as_mut_ptr()));
    gl!(s, glGetTexLevelParameterfv(target, 0, what, f.as_mut_ptr()));
    (i[0], f[0])
}

fn levels(s: &mut Sweep) {
    unsafe { (s.ctx.gl.bind_texture)(GL_TEXTURE_2D, s.tex) };
    let width = level(s, GL_TEXTURE_2D, 0x1000);
    s.judge("glGetTexLevelParameteriv", width.0 == SIZE, || format!("{} texels wide, not {SIZE}", width.0));
    s.judge("glGetTexLevelParameterfv", width.1 == SIZE as f32, || format!("{} texels wide, not {SIZE}", width.1));
}

fn masks(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glSampleMaski", "glGetMultisamplefv"];
    let needs = ["glRenderbufferStorageMultisample", "glBlitFramebuffer"];
    if !s.due(names[0]) || s.blocked(&names, &needs) {
        return;
    }
    let (target, mut rb) = (GL_RENDERBUFFER, 0);
    unsafe {
        (gl.gen_renderbuffers)(1, &mut rb);
        (gl.bind_renderbuffer)(target, rb);
    }
    gl!(s, glRenderbufferStorageMultisample(target, 4, GL_RGBA8, SIZE, SIZE));
    let ms = s.show(GL_TEXTURE_2D, 0, 0);
    unsafe { (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, rb) };
    s.clear([0.0; 4]);
    let at = [0, 3].map(|i| {
        let mut v = [-1.0f32; 2];
        gl!(s, glGetMultisamplefv(0x8E50, i, v.as_mut_ptr())); // GL_SAMPLE_POSITION
        v
    });
    let inside = at.iter().flatten().all(|v| (0.0..=1.0).contains(v)) && at[0] != at[1];
    s.judge(names[1], inside, || format!("samples 0 and 3 lie at {at:?}"));

    // Only two samples of four become green, which makes a half in the end.
    unsafe { (gl.enable)(0x8E51) }; // GL_SAMPLE_MASK
    gl!(s, glSampleMaski(0, 0b0101));
    s.paint(GREEN_F, 0.0);
    gl!(s, glSampleMaski(0, !0));
    unsafe {
        (gl.disable)(0x8E51);
        (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, s.fbo);
    }
    gl!(s, glBlitFramebuffer(0, 0, SIZE, SIZE, 0, 0, SIZE, SIZE, GL_COLOR_BUFFER_BIT, GL_NEAREST));
    s.hide(ms);
    let (p, half) = (s.pixel(8, 8), [0, 128, 0, 128]);
    s.judge(names[0], near(p, half), || wrong_pixel(p, half));
    unsafe { (gl.delete_renderbuffers)(1, &rb) };
}

fn samples(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let name = "glTexStorage2DMultisample";
    if !s.due(name) {
        return;
    }
    let (target, mut tex) = (0x9100, 0); // GL_TEXTURE_2D_MULTISAMPLE
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
    }
    // Storage is there for good, so asking for it twice is wrong.
    gl!(s, glTexStorage2DMultisample(target, 4, GL_RGBA8, SIZE, SIZE, GL_TRUE));
    s.judge(name, true, String::new);
    gl!(s, glTexStorage2DMultisample(target, 4, GL_RGBA8, SIZE, SIZE, GL_TRUE));
    s.judge_error(name, &[GL_INVALID_OPERATION]);
    let fs = "uniform highp sampler2DMS uTex; uniform int uSample; out vec4 color;
void main() { color = texelFetch(uTex, ivec2(gl_FragCoord.xy), uSample); }";
    let (vs, fs) = (format!("{}{QUAD_VS}", header(s)), format!("{}{fs}", header(s)));
    match gl.compile_program(&vs, &fs, &[(0, "aPos")]) {
        Ok(prog) => {
            if s.fine(name) {
                let fbo = s.show(target, tex, 0);
                s.clear(GREEN_F);
                s.hide(fbo);
                let got = [0, 1, 2, 3].map(|i| {
                    unsafe {
                        (gl.use_program)(prog);
                        (gl.uniform1i)(gl.uloc(prog, c"uSample"), i);
                    }
                    s.fill();
                    s.pixel(8, 8)
                });
                s.judge(name, got == [GREEN; 4], || format!("the samples show {got:?}"));
            }
            if s.fine(name) && s.fine("glGetTexLevelParameteriv") {
                let count = level(s, target, 0x9106).0; // GL_TEXTURE_SAMPLES
                s.judge(name, count >= 4, || format!("{count} samples, not 4"));
            }
            unsafe { (gl.delete_program)(prog) };
        }
        Err(e) => eprintln!("[commands] {name}: {e}"),
    }
    unsafe {
        (gl.bind_texture)(target, 0);
        (gl.delete_textures)(1, &tex);
    }
}

fn empty_framebuffer(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glFramebufferParameteri", "glGetFramebufferParameteriv"];
    if !s.due(names[0]) {
        return;
    }
    let (mut fbo, target, complete) = (0, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE);
    unsafe {
        (gl.gen_framebuffers)(1, &mut fbo);
        (gl.bind_framebuffer)(target, fbo);
    }
    // Without a size of its own it is not complete.
    let before = unsafe { (gl.check_framebuffer_status)(target) };
    gl!(s, glFramebufferParameteri(target, 0x9310, 32)); // GL_FRAMEBUFFER_DEFAULT_WIDTH
    gl!(s, glFramebufferParameteri(target, 0x9311, 8)); // GL_FRAMEBUFFER_DEFAULT_HEIGHT
    let after = unsafe { (gl.check_framebuffer_status)(target) };
    s.judge(names[0], before != complete && after == complete, || {
        format!("status 0x{before:x} without a size and 0x{after:x} with one")
    });
    if !s.blocked(&names[1..], &names[..1]) {
        let told = [0x9310, 0x9311].map(|q| {
            let mut v = [UNSET; 4];
            gl!(s, glGetFramebufferParameteriv(target, q, v.as_mut_ptr()));
            v[0]
        });
        s.judge(names[1], told == [32, 8], || format!("size {told:?}, not [32, 8]"));
    }
    // A draw into nothing still counts its samples, up to the width given here.
    let queries = ["glGenQueries", "glBeginQuery", "glEndQuery", "glGetQueryObjectuiv", "glDeleteQueries"];
    if s.fine(names[0]) && queries.iter().all(|name| s.fine(name)) {
        let seen = [24, 40].map(|x| {
            let (any, mut q, mut v) = (0x8C2F, 0u32, [77u32; 4]);
            gl!(s, glGenQueries(1, &mut q));
            unsafe { (gl.viewport)(x, 0, 4, 4) };
            gl!(s, glBeginQuery(any, q));
            s.paint(GREEN_F, 0.0);
            gl!(s, glEndQuery(any));
            gl!(s, glGetQueryObjectuiv(q, 0x8866, v.as_mut_ptr()));
            gl!(s, glDeleteQueries(1, &q));
            v[0]
        });
        s.judge(names[0], seen[0] != 0 && seen[0] != 77 && seen[1] == 0, || {
            format!("samples pass inside of it: {}, outside: {}", seen[0], seen[1])
        });
    }
    s.hide(fbo);
}
