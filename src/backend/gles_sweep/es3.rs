//! The 104 commands that OpenGL ES 3.0 adds.

use super::es2::{arrived, compressed_block, emptied, judge_bound, judge_gone, judge_is, set};
use super::*;

pub(super) const PARTS: &[Part] = &[
    ("limits", limits),
    ("vertex array objects", vertex_arrays),
    ("mapped buffers", mapping),
    ("unsigned and oblong uniforms", |s| uniforms(s, false)),
    ("uniform blocks", blocks),
    ("integer attributes", integer_attributes),
    ("instances", instances),
    ("queries", queries),
    ("transform feedback objects", feedback_objects),
    ("transform feedback", feedback),
    ("samplers", samplers),
    ("fences", fences),
    ("textures with layers", layers),
    ("compressed textures with layers", compressed_layers),
    ("immutable textures", storage),
    ("several targets", targets),
    ("clearing one attachment", clears),
    ("blits, samples and invalidation", blits),
    ("program binaries", binaries),
];

const QUAD_VS: &str = "in vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }";

/// Compiles shaders in the language of ES 3.0.
pub(super) fn program3(s: &Sweep, vs: &str, fs: &str, attribs: &[(u32, &str)]) -> Result<GLuint, String> {
    let vs = format!("{}{vs}", sh::vs_es3_raw_header(s.ctx.dialect));
    let fs = format!("{}{fs}", sh::fs_es3_raw_header(s.ctx.dialect));
    s.ctx.gl.compile_program(&vs, &fs, attribs)
}

/// The commands that `contents` needs.
pub(super) const READING: [&str; 2] = ["glMapBufferRange", "glUnmapBuffer"];

/// What a range of a buffer holds.
pub(super) fn contents(s: &Sweep, target: GLenum, offset: GLintptr, len: usize) -> Vec<u8> {
    let p = gl!(s, glMapBufferRange(target, offset, len as GLsizeiptr, 1)); // GL_MAP_READ_BIT
    if !is_address(p) {
        return Vec::new();
    }
    let out = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) }.to_vec();
    gl!(s, glUnmapBuffer(target));
    out
}

fn limits(s: &mut Sweep) {
    let count = s.int(GL_NUM_EXTENSIONS);
    let first = string_at(gl!(s, glGetStringi(GL_EXTENSIONS, 0)));
    s.judge("glGetStringi", count <= 0 || first.starts_with("GL_"), || format!("{first:?} of {count} extensions"));
    let (small, mut large) = (s.int(0x0D33), [i64::from(UNSET); 4]); // GL_MAX_TEXTURE_SIZE
    gl!(s, glGetInteger64v(0x0D33, large.as_mut_ptr()));
    s.judge("glGetInteger64v", large[0] == i64::from(small), || format!("{}, not {small}", large[0]));
}

fn vertex_arrays(s: &mut Sweep) {
    let names = ["glGenVertexArrays", "glBindVertexArray", "glIsVertexArray", "glDeleteVertexArrays"];
    let mut a = [0u32; 2];
    gl!(s, glGenVertexArrays(2, a.as_mut_ptr()));
    s.judge(names[0], a[0] != 0 && a[1] != 0 && a[0] != a[1], || format!("names {a:?}"));
    if s.blocked(&names[1..], &names[..1]) {
        return;
    }
    // The strip belongs to the first object, so the second one draws nothing.
    let before = gl!(s, glIsVertexArray(a[0]));
    s.color(GREEN_F, 0.0);
    gl!(s, glBindVertexArray(a[0]));
    s.bind_quad();
    let draw = |s: &Sweep| {
        unsafe { (s.ctx.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4) };
        s.pixel(8, 8)
    };
    gl!(s, glBindVertexArray(a[1]));
    let second = draw(s);
    gl!(s, glBindVertexArray(a[0]));
    let first = draw(s);
    s.judge(names[1], (first, second) == (GREEN, BLACK), || {
        format!("{first:?} with the strip and {second:?} without it")
    });
    if !s.blocked(&names[2..], &names[1..2]) {
        let after = gl!(s, glIsVertexArray(a[0]));
        judge_is(s, names[2], before, after);
        gl!(s, glDeleteVertexArrays(2, a.as_ptr()));
        judge_gone(s, names[3], 0x85B5);
    }
}

fn mapping(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (from, to) = (0x8F36, 0x8F37); // GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER
    let numbers: [u8; 64] = std::array::from_fn(|i| i as u8 + 1);
    let mut b = [s.make_buffer(from, &numbers), s.make_buffer(to, &[0; 64])];
    let mut size = i64::from(UNSET);
    gl!(s, glGetBufferParameteri64v(from, 0x8764, &mut size));
    s.judge("glGetBufferParameteri64v", size == 64, || format!("{size} bytes, not 64"));

    let strip = s.make_buffer(from, bytes_of(&[[0.0; 4].as_slice(), &STRIP].concat()));
    gl!(s, glCopyBufferSubData(from, to, 16, 8, 32));
    let p = s.strip_in(b[1], 8);
    s.judge("glCopyBufferSubData", p == GREEN, || wrong_pixel(p, GREEN));

    let names = ["glMapBufferRange", "glGetBufferPointerv", "glUnmapBuffer", "glFlushMappedBufferRange"];
    unsafe { (gl.bind_buffer)(from, b[0]) };
    let p = gl!(s, glMapBufferRange(from, 16, 32, 1)); // GL_MAP_READ_BIT
    let read = if is_address(p) { unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 32) }.to_vec() } else { vec![] };
    s.judge(names[0], read == numbers[16..48], || format!("{} bytes that differ", read.len()));
    if !s.blocked(&names[1..], &names[..1]) {
        let mut told: *mut c_void = std::ptr::null_mut();
        gl!(s, glGetBufferPointerv(from, 0x88BD, &mut told));
        s.judge(names[1], told == p, || format!("{told:?}, not {p:?}"));
        // Nothing else may write to a buffer as long as it is mapped.
        let whole = gl!(s, glUnmapBuffer(from));
        unsafe { (gl.buffer_sub_data)(from, 0, 4, numbers.as_ptr().cast()) };
        s.judge(names[2], whole == GL_TRUE, || format!("the answer is {whole}"));
    }
    if !s.blocked(&names[3..], &names[2..3]) {
        // Without a mapping there is nothing to flush.
        gl!(s, glFlushMappedBufferRange(from, 0, 32));
        s.judge_error(names[3], &[GL_INVALID_OPERATION]);
        let p = gl!(s, glMapBufferRange(from, 0, 64, GL_MAP_WRITE_BIT | 0x10)); // GL_MAP_FLUSH_EXPLICIT_BIT
        if is_address(p) {
            unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), 64) }.fill(200);
        }
        gl!(s, glFlushMappedBufferRange(from, 0, 64));
        gl!(s, glUnmapBuffer(from));
        let got = contents(s, from, 0, 64);
        s.judge(names[3], got == [200; 64], || "what was written did not arrive".into());
    }
    b[1] = strip;
    unsafe { (gl.delete_buffers)(2, b.as_ptr()) };
}

const UNSIGNED_FS: &str = "
uniform uint u1; uniform uvec2 u2; uniform uvec3 u3; uniform uvec4 u4;
out vec4 color;
void main() {
    float bad = 0.0;
    if (u1 != 21u) bad += 1.0;
    if (u2 != uvec2(22u, 23u)) bad += 2.0;
    if (u3 != uvec3(24u, 25u, 26u)) bad += 4.0;
    if (u4 != uvec4(27u, 28u, 29u, 4000000000u)) bad += 8.0;
    color = vec4(bad / 255.0, 1.0, 0.0, 1.0);
}
";

const OBLONG_FS: &str = "
uniform mat2x3 a; uniform mat2x4 b; uniform mat3x2 c; uniform mat3x4 d; uniform mat4x2 e; uniform mat4x3 f;
out vec4 color;
void main() {
    float bad = 0.0;
    if (a[0] != vec3(1.0, 2.0, 3.0) || a[1] != vec3(4.0, 5.0, 6.0)) bad += 1.0;
    if (b[0] != vec4(1.0, 2.0, 3.0, 4.0) || b[1] != vec4(5.0, 6.0, 7.0, 8.0)) bad += 2.0;
    if (c[0] != vec2(1.0, 2.0) || c[1] != vec2(3.0, 4.0) || c[2] != vec2(5.0, 6.0)) bad += 4.0;
    if (d[0] != vec4(1.0, 2.0, 3.0, 4.0) || d[1] != vec4(5.0, 6.0, 7.0, 8.0)
        || d[2] != vec4(9.0, 10.0, 11.0, 12.0)) bad += 8.0;
    if (e[0] != vec2(1.0, 2.0) || e[1] != vec2(3.0, 4.0) || e[2] != vec2(5.0, 6.0) || e[3] != vec2(7.0, 8.0)) bad += 16.0;
    if (f[0] != vec3(1.0, 2.0, 3.0) || f[1] != vec3(4.0, 5.0, 6.0) || f[2] != vec3(7.0, 8.0, 9.0)
        || f[3] != vec3(10.0, 11.0, 12.0)) bad += 32.0;
    color = vec4(bad / 255.0, 1.0, 0.0, 1.0);
}
";

/// The ways to set a uniform that ES 3.0 adds, or their forms that name the program.
pub(super) fn uniforms(s: &mut Sweep, direct: bool) {
    let gl = &s.ctx.gl;
    let at = [(0, "aPos")];
    let (unsigned, oblong) = match (program3(s, QUAD_VS, UNSIGNED_FS, &at), program3(s, QUAD_VS, OBLONG_FS, &at)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            let mut names = if direct { family(31, "glProgramUniform") } else { family(30, "glUniform") };
            names.retain(|n| !n.contains("Block"));
            return s.give_up(&names, &e);
        }
    };
    let l = [c"u1", c"u2", c"u3", c"u4"].map(|n| gl.uloc(unsigned, n));
    let in_use = if direct { s.solid.prog } else { unsigned };
    let d = direct.then_some(unsigned);
    unsafe { (gl.use_program)(in_use) };
    let one = [
        set!(s, d, glUniform1ui, glProgramUniform1ui, l[0], 21),
        set!(s, d, glUniform2ui, glProgramUniform2ui, l[1], 22, 23),
        set!(s, d, glUniform3ui, glProgramUniform3ui, l[2], 24, 25, 26),
        set!(s, d, glUniform4ui, glProgramUniform4ui, l[3], 27, 28, 29, 4_000_000_000),
    ];
    arrived(s, unsigned, &one);
    if !s.blocked(&["glGetUniformuiv"], &one[3..]) {
        let mut v = [0u32; 16];
        gl!(s, glGetUniformuiv(unsigned, l[3], v.as_mut_ptr()));
        s.judge("glGetUniformuiv", v[..4] == [27, 28, 29, 4_000_000_000], || format!("{:?}", &v[..4]));
    }
    let many = |s: &Sweep, u: [&[u32]; 4]| {
        unsafe { (s.ctx.gl.use_program)(in_use) };
        [
            set!(s, d, glUniform1uiv, glProgramUniform1uiv, l[0], 1, u[0].as_ptr()),
            set!(s, d, glUniform2uiv, glProgramUniform2uiv, l[1], 1, u[1].as_ptr()),
            set!(s, d, glUniform3uiv, glProgramUniform3uiv, l[2], 1, u[2].as_ptr()),
            set!(s, d, glUniform4uiv, glProgramUniform4uiv, l[3], 1, u[3].as_ptr()),
        ]
    };
    let names = many(s, [&[0; 4]; 4]);
    if one.iter().all(|name| s.fine(name)) {
        emptied(s, unsigned, &names);
    }
    many(s, [&[21], &[22, 23], &[24, 25, 26], &[27, 28, 29, 4_000_000_000]]);
    arrived(s, unsigned, &names);

    let l = [c"a", c"b", c"c", c"d", c"e", c"f"].map(|n| gl.uloc(oblong, n));
    let d = direct.then_some(oblong);
    unsafe { (gl.use_program)(if direct { s.solid.prog } else { oblong }) };
    let m: [f32; 12] = std::array::from_fn(|i| i as f32 + 1.0);
    let names = [
        set!(s, d, glUniformMatrix2x3fv, glProgramUniformMatrix2x3fv, l[0], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix2x4fv, glProgramUniformMatrix2x4fv, l[1], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix3x2fv, glProgramUniformMatrix3x2fv, l[2], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix3x4fv, glProgramUniformMatrix3x4fv, l[3], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix4x2fv, glProgramUniformMatrix4x2fv, l[4], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix4x3fv, glProgramUniformMatrix4x3fv, l[5], 1, GL_FALSE, m.as_ptr()),
    ];
    arrived(s, oblong, &names);
    unsafe {
        (gl.delete_program)(unsigned);
        (gl.delete_program)(oblong);
    }
}

fn blocks(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (range, base, binding) = ("glBindBufferRange", "glBindBufferBase", "glUniformBlockBinding");
    let names = [
        "glGetUniformBlockIndex",
        "glGetActiveUniformBlockName",
        "glGetActiveUniformBlockiv",
        "glGetUniformIndices",
        "glGetActiveUniformsiv",
        range,
        base,
        binding,
        "glGetIntegeri_v",
        "glGetInteger64i_v",
    ];
    let fs = "layout(std140) uniform Block { vec4 first; vec4 second; };
out vec4 color;
void main() { color = first.x > 0.5 ? second : vec4(1.0); }";
    let prog = match program3(s, QUAD_VS, fs, &[(0, "aPos")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let index = [c"Block", c"None"].map(|n| gl!(s, glGetUniformBlockIndex(prog, n.as_ptr())));
    s.judge(names[0], index == [0, GL_INVALID_INDEX], || format!("{index:?} for a block and for none"));
    let (mut len, mut name) = (UNSET, [0u8; 32]);
    gl!(s, glGetActiveUniformBlockName(prog, 0, 32, &mut len, name.as_mut_ptr().cast()));
    s.judge(names[1], text(&name) == "Block" && len == 5, || format!("{:?}", text(&name)));
    let mut size = [UNSET; 4];
    gl!(s, glGetActiveUniformBlockiv(prog, 0, 0x8A40, size.as_mut_ptr())); // GL_UNIFORM_BLOCK_DATA_SIZE
    s.judge(names[2], size[0] >= 32, || format!("{} bytes, not 32", size[0]));
    let (members, mut at) = ([c"first".as_ptr(), c"second".as_ptr()], [77u32; 2]);
    gl!(s, glGetUniformIndices(prog, 2, members.as_ptr(), at.as_mut_ptr()));
    s.judge(names[3], at == [0, 1] || at == [1, 0], || format!("indices {at:?}"));
    let mut offsets = [UNSET; 2];
    gl!(s, glGetActiveUniformsiv(prog, 2, [0u32, 1].as_ptr(), 0x8A3B, offsets.as_mut_ptr())); // GL_UNIFORM_OFFSET
    offsets.sort();
    s.judge(names[4], offsets == [0, 16], || format!("offsets {offsets:?}, not [0, 16]"));

    // The green block lies behind other data.
    let target = GL_UNIFORM_BUFFER;
    let step = s.int(0x8A34).clamp(16, 1 << 16) as usize;
    let mut data = vec![0u8; step + 32];
    data[step..].copy_from_slice(bytes_of(&[1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]));
    let green = s.make_buffer(target, &data);
    let blue = s.make_buffer(target, bytes_of(&[1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]));
    let picture = |s: &Sweep| {
        s.canvas();
        unsafe { (s.ctx.gl.use_program)(prog) };
        s.fill();
        s.pixel(8, 8)
    };
    gl!(s, glBindBufferRange(target, 0, green, step as GLintptr, 32));
    let p = picture(s);
    s.judge(range, p == GREEN, || wrong_pixel(p, GREEN));
    gl!(s, glBindBufferBase(target, 0, blue));
    let p = picture(s);
    s.judge(base, p == BLUE, || wrong_pixel(p, BLUE));
    if !s.blocked(&["glGetInteger64i_v"], &[range]) {
        gl!(s, glBindBufferRange(target, 3, green, step as GLintptr, 32));
        let mut start = [i64::from(UNSET); 4];
        gl!(s, glGetInteger64i_v(0x8A29, 3, start.as_mut_ptr())); // GL_UNIFORM_BUFFER_START
        s.judge("glGetInteger64i_v", start[0] == step as i64, || format!("start {}, not {step}", start[0]));
        // The block now looks at the green buffer instead of the blue one.
        if !s.blocked(&[binding], &[base]) {
            gl!(s, glUniformBlockBinding(prog, 0, 3));
            let p = picture(s);
            s.judge(binding, p == GREEN, || wrong_pixel(p, GREEN));
        }
    }
    if !s.blocked(&["glGetIntegeri_v", binding], &[base]) {
        gl!(s, glBindBufferBase(target, 2, blue));
        let mut bound = [UNSET; 4];
        gl!(s, glGetIntegeri_v(0x8A28, 2, bound.as_mut_ptr())); // GL_UNIFORM_BUFFER_BINDING
        s.judge("glGetIntegeri_v", bound[0] == blue as GLint, || format!("buffer {}, not {blue}", bound[0]));
    }
    unsafe {
        (gl.delete_buffers)(2, [green, blue].as_ptr());
        (gl.delete_program)(prog);
    }
}

fn integer_attributes(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = [
        "glVertexAttribI4i",
        "glVertexAttribI4ui",
        "glVertexAttribI4iv",
        "glVertexAttribI4uiv",
        "glVertexAttribIPointer",
        "glGetVertexAttribIiv",
        "glGetVertexAttribIuiv",
    ];
    let vs = "in vec2 aPos; in ivec4 aInt; in uvec4 aUint; flat out ivec4 vInt; flat out uvec4 vUint;
void main() { vInt = aInt; vUint = aUint; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let fs = "flat in ivec4 vInt; flat in uvec4 vUint; uniform int uCase; out vec4 color;
void main() {
    ivec4 i = uCase == 0 ? ivec4(-1, 2, -70000, 4) : uCase == 1 ? ivec4(9, -8, 7, -6) : ivec4(-300, 200, -100, 50);
    uvec4 u = uCase == 0 ? uvec4(5u, 6u, 7u, 4000000000u) : uvec4(1u, 3u, 5u, 7u);
    color = vec4(vInt == i ? 1.0 : 0.0, vUint == u ? 1.0 : 0.0, 1.0, 1.0);
}";
    let prog = match program3(s, vs, fs, &[(0, "aPos"), (1, "aInt"), (2, "aUint")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let case = gl.uloc(prog, c"uCase");
    let picture = |s: &Sweep, k: GLint| {
        s.canvas();
        unsafe {
            (s.ctx.gl.use_program)(prog);
            (s.ctx.gl.uniform1i)(case, k);
        }
        s.fill();
        s.pixel(8, 8)
    };
    for k in 0..2 {
        let (i, u) = if k == 0 {
            gl!(s, glVertexAttribI4i(1, -1, 2, -70_000, 4));
            gl!(s, glVertexAttribI4ui(2, 5, 6, 7, 4_000_000_000));
            ([-1, 2, -70_000, 4], [5, 6, 7, 4_000_000_000])
        } else {
            gl!(s, glVertexAttribI4iv(1, [9, -8, 7, -6].as_ptr()));
            gl!(s, glVertexAttribI4uiv(2, [1u32, 3, 5, 7].as_ptr()));
            ([9, -8, 7, -6], [1, 3, 5, 7])
        };
        let p = picture(s, k);
        let (int, uint) = (names[2 * k as usize], names[2 * k as usize + 1]);
        s.judge(int, p[2] == 255 && p[0] == 255, || "the shader sees other numbers".into());
        s.judge(uint, p[2] == 255 && p[1] == 255, || "the shader sees other numbers".into());
        let (mut got_i, mut got_u) = ([UNSET; 4], [77u32; 4]);
        if !s.blocked(&names[5..6], &[int]) {
            gl!(s, glGetVertexAttribIiv(1, 0x8626, got_i.as_mut_ptr()));
            s.judge(names[5], got_i == i, || format!("{got_i:?}, not {i:?}"));
        }
        if !s.blocked(&names[6..7], &[uint]) {
            gl!(s, glGetVertexAttribIuiv(2, 0x8626, got_u.as_mut_ptr()));
            s.judge(names[6], got_u == u, || format!("{got_u:?}, not {u:?}"));
        }
    }
    // The same four numbers for each vertex, behind eight other bytes. The
    // array of floats keeps a stub from leaving no array at all.
    let one: [i16; 4] = [-300, 200, -100, 50];
    let data = [[0i16; 4], one, one, one, one].concat();
    let b = s.make_buffer(GL_ARRAY_BUFFER, bytes_of(&data));
    unsafe {
        (gl.vertex_attrib_pointer)(1, 4, GL_SHORT, GL_FALSE, 8, std::ptr::null());
        (gl.enable_vertex_attrib_array)(1);
    }
    gl!(s, glVertexAttribIPointer(1, 4, GL_SHORT, 8, 8 as *const c_void));
    let p = picture(s, 2);
    s.judge(names[4], p[2] == 255 && p[0] == 255, || "the shader sees other numbers".into());
    unsafe {
        (gl.disable_vertex_attrib_array)(1);
        (gl.delete_buffers)(1, &b);
        (gl.delete_program)(prog);
    }
}

fn instances(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glDrawArraysInstanced", "glDrawElementsInstanced", "glVertexAttribDivisor", "glDrawRangeElements"];
    // Each instance is a quarter of the picture further to the right. It has
    // its own color, or the one from an array.
    let vs = "in vec2 aPos; in vec4 aColor; uniform int uArray; out vec4 vColor;
void main() {
    vec4 own = gl_InstanceID == 0 ? vec4(1.0, 0.0, 0.0, 1.0)
        : gl_InstanceID == 1 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(0.0, 0.0, 1.0, 1.0);
    vColor = uArray == 1 ? aColor : own;
    gl_Position = vec4((aPos.x * 0.5 + 0.5 + float(gl_InstanceID)) * 0.5 - 1.0, aPos.y, 0.0, 1.0);
}";
    let fs = "in vec4 vColor; out vec4 color; void main() { color = vColor; }";
    let prog = match program3(s, vs, fs, &[(0, "aPos"), (1, "aColor")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let array = gl.uloc(prog, c"uArray");
    let row = |s: &Sweep| [1, 5, 9, 13].map(|x| s.pixel(x, 8));
    let colors = s.make_buffer(GL_ARRAY_BUFFER, &[BLUE, GREEN, RED, [255; 4]].concat());
    unsafe {
        (gl.vertex_attrib_pointer)(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, std::ptr::null());
        (gl.use_program)(prog);
        (gl.uniform1i)(array, 0);
    }
    s.bind_quad();
    gl!(s, glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 3));
    let (got, want) = (row(s), [RED, GREEN, BLUE, BLACK]);
    s.judge(names[0], got == want, || format!("the picture shows {got:?}, not {want:?}"));

    s.canvas();
    let indices = s.make_buffer(GL_ELEMENT_ARRAY_BUFFER, bytes_of(&[0u16, 1, 2, 2, 1, 3]));
    gl!(s, glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null(), 2));
    let (got, want) = (row(s), [RED, GREEN, BLACK, BLACK]);
    s.judge(names[1], got == want, || format!("the picture shows {got:?}, not {want:?}"));

    if !s.blocked(&names[2..3], &names[..1]) {
        s.canvas();
        unsafe {
            (gl.uniform1i)(array, 1);
            (gl.enable_vertex_attrib_array)(1);
        }
        gl!(s, glVertexAttribDivisor(1, 1));
        gl!(s, glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 2));
        let (got, want) = (row(s), [BLUE, GREEN, BLACK, BLACK]);
        s.judge(names[2], got == want, || format!("the picture shows {got:?}, not {want:?}"));
        gl!(s, glVertexAttribDivisor(1, 0));
        unsafe { (gl.disable_vertex_attrib_array)(1) };
    }

    s.canvas();
    s.color(GREEN_F, 0.0);
    gl!(s, glDrawRangeElements(GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, std::ptr::null()));
    let p = s.pixel(8, 8);
    s.judge(names[3], p == GREEN, || wrong_pixel(p, GREEN));
    unsafe {
        (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
        (gl.delete_buffers)(2, [colors, indices].as_ptr());
        (gl.delete_program)(prog);
    }
}

fn queries(s: &mut Sweep) {
    let any = 0x8C2F; // GL_ANY_SAMPLES_PASSED
    let names = [
        "glGenQueries",
        "glEndQuery",
        "glGetQueryObjectuiv",
        "glBeginQuery",
        "glIsQuery",
        "glGetQueryiv",
        "glDeleteQueries",
    ];
    let mut q = [0u32; 3];
    gl!(s, glGenQueries(3, q.as_mut_ptr()));
    s.judge(names[0], q[0] != 0 && q[1] != 0 && q[0] != q[1], || format!("names {q:?}"));
    if s.blocked(&names[1..], &names[..1]) {
        return;
    }
    let result = |s: &Sweep, q: GLuint| {
        let mut v = [77u32; 4];
        gl!(s, glGetQueryObjectuiv(q, 0x8866, v.as_mut_ptr())); // GL_QUERY_RESULT
        v[0]
    };
    // No query runs yet, and none has ever run.
    gl!(s, glEndQuery(any));
    s.judge_error(names[1], &[GL_INVALID_OPERATION]);
    result(s, q[2]);
    s.judge_error(names[2], &[GL_INVALID_OPERATION]);
    // A query that nothing can end would still run when the context goes away.
    if s.blocked(&names[3..], &names[1..2]) {
        return;
    }

    let before = gl!(s, glIsQuery(q[0]));
    let current = |s: &Sweep| {
        let mut v = [UNSET; 4];
        gl!(s, glGetQueryiv(any, 0x8865, v.as_mut_ptr())); // GL_CURRENT_QUERY
        v[0]
    };
    let idle = current(s);
    s.quiet();
    gl!(s, glBeginQuery(any, q[0]));
    s.judge(names[3], true, String::new);
    gl!(s, glBeginQuery(any, q[1])); // one at a time
    s.judge_error(names[3], &[GL_INVALID_OPERATION]);
    if s.blocked(&names[4..], &names[3..4]) {
        return;
    }
    let active = current(s);
    s.judge(names[5], idle == 0 && active == q[0] as GLint, || format!("{idle}, and then {active} for query {}", q[0]));
    let after = gl!(s, glIsQuery(q[0]));
    judge_is(s, names[4], before, after);
    s.paint(GREEN_F, 0.0);
    gl!(s, glEndQuery(any));
    s.judge(names[1], true, String::new);
    if s.blocked(&names[6..], &[names[1], names[2]]) {
        return;
    }
    // The scissor hides the second square.
    gl!(s, glBeginQuery(any, q[1]));
    unsafe {
        (s.ctx.gl.enable)(GL_SCISSOR_TEST);
        (s.ctx.gl.scissor)(0, 0, 0, 0);
    }
    s.paint(RED_F, 0.0);
    unsafe { (s.ctx.gl.disable)(GL_SCISSOR_TEST) };
    gl!(s, glEndQuery(any));
    let got = [result(s, q[0]), result(s, q[1])];
    s.judge(names[2], got[0] != 0 && got[0] != 77 && got[1] == 0, || {
        format!("{} for a visible square and {} for a hidden one", got[0], got[1])
    });
    gl!(s, glDeleteQueries(3, q.as_ptr()));
    result(s, q[0]); // the name means nothing any more
    s.judge_error(names[6], &[GL_INVALID_OPERATION]);
}

const FEEDBACK: GLenum = 0x8C8E; // GL_TRANSFORM_FEEDBACK_BUFFER

fn feedback_objects(s: &mut Sweep) {
    let names =
        ["glGenTransformFeedbacks", "glBindTransformFeedback", "glIsTransformFeedback", "glDeleteTransformFeedbacks"];
    if !s.due(names[0]) {
        return;
    }
    let mut t = [0u32; 2];
    gl!(s, glGenTransformFeedbacks(2, t.as_mut_ptr()));
    s.judge(names[0], t[0] != 0 && t[1] != 0 && t[0] != t[1], || format!("names {t:?}"));
    if s.blocked(&names[1..], &names[..1]) {
        return;
    }
    let before = gl!(s, glIsTransformFeedback(t[1]));
    gl!(s, glBindTransformFeedback(0x8E22, t[1])); // GL_TRANSFORM_FEEDBACK
    judge_bound(s, names[1], 0x8E25, t[1]);
    if s.blocked(&names[2..], &names[1..2]) {
        return;
    }
    let after = gl!(s, glIsTransformFeedback(t[1]));
    judge_is(s, names[2], before, after);
    gl!(s, glDeleteTransformFeedbacks(2, t.as_ptr()));
    judge_gone(s, names[3], 0x8E25);
    gl!(s, glBindTransformFeedback(0x8E22, 0));
}

fn feedback(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (begin, end) = ("glBeginTransformFeedback", "glEndTransformFeedback");
    let (pause, resume) = ("glPauseTransformFeedback", "glResumeTransformFeedback");
    let (varyings, varying) = ("glTransformFeedbackVaryings", "glGetTransformFeedbackVarying");
    let vs = "out float vOut;
void main() { vOut = float(gl_VertexID) + 0.25; gl_PointSize = 1.0; gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }";
    let fs = "in float vOut; out vec4 color; void main() { color = vec4(vOut); }";
    let prog = match program3(s, vs, fs, &[]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&[varyings, varying, begin, end, pause, resume], &e),
    };
    let list = [c"vOut".as_ptr()];
    gl!(s, glTransformFeedbackVaryings(prog, 1, list.as_ptr(), 0x8C8C)); // GL_INTERLEAVED_ATTRIBS
    let mut count = UNSET;
    unsafe {
        (gl.link_program)(prog);
        (gl.get_programiv)(prog, 0x8C83, &mut count);
    }
    s.judge(varyings, count == 1, || format!("{count} varyings are captured, not 1"));

    // Nothing is captured yet, so there is nothing to end, pause or resume.
    gl!(s, glEndTransformFeedback());
    s.judge_error(end, &[GL_INVALID_OPERATION]);
    let objects = s.due(pause);
    if objects {
        gl!(s, glPauseTransformFeedback());
        s.judge_error(pause, &[GL_INVALID_OPERATION]);
        gl!(s, glResumeTransformFeedback());
        s.judge_error(resume, &[GL_INVALID_OPERATION]);
    }
    if s.blocked(&[varying, begin], &[varyings, end, "glBindBufferRange"]) {
        return;
    }
    let (mut len, mut size, mut kind, mut name) = (UNSET, UNSET, 0, [0u8; 32]);
    gl!(s, glGetTransformFeedbackVarying(prog, 0, 32, &mut len, &mut size, &mut kind, name.as_mut_ptr().cast()));
    s.judge(varying, text(&name) == "vOut" && size == 1 && kind == GL_FLOAT, || {
        format!("{:?}, size {size}, type 0x{kind:x}", text(&name))
    });

    // Vertices 0 and 1, a pause with vertex 5, then 2 and 3, from byte 8 on.
    let pausing = objects && s.fine(pause) && s.fine(resume);
    let b = s.make_buffer(FEEDBACK, bytes_of(&[-1.0f32; 8]));
    unsafe {
        (gl.use_program)(prog);
        (gl.enable)(0x8C89); // GL_RASTERIZER_DISCARD
    }
    gl!(s, glBindBufferRange(FEEDBACK, 0, b, 8, 16));
    gl!(s, glBeginTransformFeedback(0)); // GL_POINTS
    s.judge(begin, true, String::new);
    gl!(s, glBeginTransformFeedback(0)); // it has begun already
    s.judge_error(begin, &[GL_INVALID_OPERATION]);
    if s.fine(begin) {
        unsafe { (gl.draw_arrays)(0, 0, 2) };
        if pausing {
            gl!(s, glPauseTransformFeedback());
            let paused = s.int(0x8E23);
            s.judge(pause, paused == 1, || "it goes on".into());
            unsafe { (gl.draw_arrays)(0, 5, 1) };
            gl!(s, glResumeTransformFeedback());
            let paused = s.int(0x8E23);
            s.judge(resume, paused == 0, || "it stays paused".into());
        }
        unsafe { (gl.draw_arrays)(0, 2, 2) };
        s.judge(begin, true, String::new);
        gl!(s, glEndTransformFeedback());
        s.judge(end, true, String::new);
        if READING.iter().all(|name| s.fine(name)) {
            let bytes = contents(s, FEEDBACK, 0, 32);
            let got: Vec<f32> = bytes.as_chunks().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
            let want = [-1.0, -1.0, 0.25, 1.25, 2.25, 3.25, -1.0, -1.0];
            // Vertex 5 got in although it was drawn during the pause.
            let blame = if got.contains(&5.25) { pause } else { begin };
            s.judge(blame, got == want, || format!("the buffer has {got:?}, not {want:?}"));
        }
    }
    unsafe {
        (gl.disable)(0x8C89);
        (gl.bind_buffer)(FEEDBACK, 0);
        (gl.delete_buffers)(1, &b);
        (gl.use_program)(s.solid.prog);
        (gl.delete_program)(prog);
    }
}

fn samplers(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let setters = ["glSamplerParameteri", "glSamplerParameteriv", "glSamplerParameterf", "glSamplerParameterfv"];
    let getters = ["glGetSamplerParameteriv", "glGetSamplerParameterfv"];
    let (bind, is, delete) = ("glBindSampler", "glIsSampler", "glDeleteSamplers");
    let mut m = [0u32; 2];
    gl!(s, glGenSamplers(2, m.as_mut_ptr()));
    s.judge("glGenSamplers", m[0] != 0 && m[1] != 0 && m[0] != m[1], || format!("names {m:?}"));
    if s.blocked(&[&setters[..], &getters, &[bind, is, delete]].concat(), &["glGenSamplers"]) {
        return;
    }
    // Four values, each through another setter, and both getters look at all of
    // them. What two agree on was set and read as it should be.
    let (min, mag, min_lod, max_lod) = (GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, 0x813A, 0x813B);
    let nearest = GL_NEAREST as GLint;
    gl!(s, glSamplerParameteri(m[0], min, nearest));
    gl!(s, glSamplerParameteriv(m[0], mag, &nearest));
    gl!(s, glSamplerParameterf(m[0], min_lod, -2.0));
    gl!(s, glSamplerParameterfv(m[0], max_lod, &3.0));
    let want = [nearest, nearest, -2, 3];
    let ints = [min, mag, min_lod, max_lod].map(|what| {
        let mut v = [UNSET; 4];
        gl!(s, glGetSamplerParameteriv(m[0], what, v.as_mut_ptr()));
        v[0]
    });
    let floats = [min, mag, min_lod, max_lod].map(|what| {
        let mut v = [UNSET as f32; 4];
        gl!(s, glGetSamplerParameterfv(m[0], what, v.as_mut_ptr()));
        v[0]
    });
    for i in 0..4 {
        let seen = ints[i] == want[i] || floats[i] == want[i] as f32;
        s.judge(setters[i], seen, || format!("the value is {} or {}, not {}", ints[i], floats[i], want[i]));
    }
    let agree = |got: &dyn Fn(usize) -> bool| (0..4).filter(|&i| got(i)).count() >= 3;
    s.judge(getters[0], agree(&|i| ints[i] == want[i]), || format!("{ints:?}, not {want:?}"));
    s.judge(getters[1], agree(&|i| floats[i] == want[i] as f32), || format!("{floats:?}, not {want:?}"));
    let got = (gl!(s, glIsSampler(m[0])), gl!(s, glIsSampler(m[0] + 1000)));
    s.judge(is, got == (GL_TRUE, GL_FALSE), || format!("{got:?} for a sampler and for none"));

    // The texture wants smaller levels that it does not have, so it is black.
    // A sampler that wants none makes it visible.
    let (prog, at) = match super::es2::textured(s) {
        Ok(p) => p,
        Err(e) => return s.give_up(&[bind, delete], &e),
    };
    gl!(s, glSamplerParameteri(m[1], min, nearest));
    gl!(s, glSamplerParameterf(m[1], min, nearest as f32));
    gl!(s, glSamplerParameteriv(m[1], min, &nearest));
    let (mut tex, red) = (0, solid_bytes(RED, 4));
    unsafe {
        let (target, rgba, byte) = (GL_TEXTURE_2D, GL_RGBA, GL_UNSIGNED_BYTE);
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
        (gl.tex_image_2d)(target, 0, rgba as GLint, 2, 2, 0, rgba, byte, red.as_ptr().cast());
        (gl.use_program)(prog);
        (gl.uniform1i)(at, 0);
    }
    s.fill();
    let without = s.pixel(8, 8);
    gl!(s, glBindSampler(0, m[1]));
    s.fill();
    let with = s.pixel(8, 8);
    s.judge(bind, with == RED && without != RED, || format!("{without:?} without a sampler and {with:?} with one"));
    if !s.blocked(&[delete], &[bind]) {
        gl!(s, glDeleteSamplers(2, m.as_ptr()));
        judge_gone(s, delete, 0x8919); // GL_SAMPLER_BINDING
    }
    gl!(s, glBindSampler(0, 0));
    unsafe {
        (gl.delete_textures)(1, &tex);
        (gl.delete_program)(prog);
    }
}

fn fences(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glFenceSync", "glIsSync", "glGetSynciv", "glClientWaitSync", "glWaitSync", "glDeleteSync"];
    let complete = 0x9117; // GL_SYNC_GPU_COMMANDS_COMPLETE
    let get = |s: &Sweep, sync: GLsync, what: GLenum| {
        let (mut len, mut v) = (UNSET, [UNSET; 4]);
        gl!(s, glGetSynciv(sync, what, 1, &mut len, v.as_mut_ptr()));
        (len, v[0])
    };
    let signaled = (1, 0x9119);
    s.paint(GREEN_F, 0.0);
    let sync = gl!(s, glFenceSync(complete, 0));
    s.judge(names[0], !sync.is_null() && sync as usize != complete as usize, || format!("{sync:?} is no fence"));
    if s.blocked(&names[1..], &names[..1]) {
        return;
    }
    let is = (gl!(s, glIsSync(sync)), gl!(s, glIsSync(std::ptr::null_mut())));
    s.judge(names[1], is == (GL_TRUE, GL_FALSE), || format!("{is:?} for a fence and for none"));
    let kind = get(s, sync, 0x9112);
    s.judge(names[2], kind == (1, 0x9116), || format!("kind {kind:x?}"));
    let waited = gl!(s, glClientWaitSync(sync, 1, 2_000_000_000));
    // GL_ALREADY_SIGNALED or GL_CONDITION_SATISFIED
    s.judge(names[3], waited == 0x911A || waited == 0x911C, || format!("0x{waited:x} after two seconds"));
    if s.fine(names[3]) {
        let state = get(s, sync, 0x9114);
        s.judge(names[2], state == signaled, || format!("state {state:x?} after waiting"));
    }
    // Only an error tells a wait on the GPU from doing nothing.
    gl!(s, glWaitSync(sync, 0, u64::MAX));
    s.judge(names[4], true, String::new);
    gl!(s, glWaitSync(sync, 1, u64::MAX));
    s.judge_error(names[4], &[GL_INVALID_VALUE]);

    // glFinish waits for a slow draw, and glFlush at least gets it done.
    let slow = "uniform float uZero; out vec4 color;
void main() {
    float x = gl_FragCoord.x;
    for (int i = 0; i < 4000; i++) x = sin(x + uZero) + 1.0;
    color = vec4(x);
}";
    if s.fine(names[2]) {
        if let Ok(prog) = program3(s, QUAD_VS, slow, &[(0, "aPos")]) {
            for name in ["glFinish", "glFlush"] {
                s.canvas();
                unsafe { (gl.use_program)(prog) };
                s.fill();
                let behind = gl!(s, glFenceSync(complete, 0));
                if name == "glFinish" {
                    gl!(s, glFinish());
                } else {
                    gl!(s, glFlush());
                }
                let mut state = get(s, behind, 0x9114);
                let start = std::time::Instant::now();
                while name == "glFlush" && state != signaled && start.elapsed().as_secs() < 3 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    state = get(s, behind, 0x9114);
                }
                s.judge(name, state == signaled, || "the commands before it are not done".into());
                gl!(s, glDeleteSync(behind));
            }
            unsafe { (gl.delete_program)(prog) };
        }
        s.quiet();
    }
    if !s.blocked(&names[5..], &names[1..2]) {
        gl!(s, glDeleteSync(sync));
        let after = gl!(s, glIsSync(sync));
        s.judge(names[5], after == GL_FALSE, || "the fence is still there".into());
    }
}

/// Shows the layers of a texture of 8 by 8 texels.
struct Viewer {
    prog: GLuint,
    target: GLenum,
    layer: GLint,
}

impl Viewer {
    fn new(s: &Sweep, target: GLenum) -> Result<Self, String> {
        let sampler = if target == GL_TEXTURE_3D { "sampler3D" } else { "sampler2DArray" };
        let precision = if s.desktop.is_none() { "highp" } else { "" };
        let fs = format!(
            "uniform {precision} {sampler} uTex; uniform int uLayer; out vec4 color;
void main() {{ color = texelFetch(uTex, ivec3(ivec2(gl_FragCoord.xy) / 2, uLayer), 0); }}"
        );
        let prog = program3(s, QUAD_VS, &fs, &[(0, "aPos")])?;
        Ok(Self { prog, target, layer: s.ctx.gl.uloc(prog, c"uLayer") })
    }

    /// A new texture that needs no smaller levels.
    fn texture(&self, s: &Sweep) -> GLuint {
        let gl = &s.ctx.gl;
        let mut tex = 0;
        unsafe {
            (gl.gen_textures)(1, &mut tex);
            (gl.bind_texture)(self.target, tex);
            (gl.tex_parameteri)(self.target, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(self.target, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
        }
        tex
    }

    /// Texels (1, 1) and (5, 5) of a layer of the texture that is bound.
    fn look(&self, s: &Sweep, layer: GLint) -> [[u8; 4]; 2] {
        s.canvas();
        unsafe {
            (s.ctx.gl.use_program)(self.prog);
            (s.ctx.gl.uniform1i)(self.layer, layer);
        }
        s.fill();
        [s.pixel(3, 3), s.pixel(11, 11)]
    }

    fn forget(self, s: &Sweep, tex: GLuint) {
        unsafe {
            (s.ctx.gl.delete_textures)(1, &tex);
            (s.ctx.gl.delete_program)(self.prog);
        }
    }
}

/// Four layers of 8 by 8 texels: red, green, blue and red.
fn four_layers() -> Vec<u8> {
    [RED, GREEN, BLUE, RED].map(|c| solid_bytes(c, 64)).concat()
}

fn layers(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glTexImage3D", "glTexSubImage3D", "glCopyTexSubImage3D", "glFramebufferTextureLayer"];
    let (array, rgba, byte) = (GL_TEXTURE_2D_ARRAY, GL_RGBA, GL_UNSIGNED_BYTE);
    let view = match Viewer::new(s, array) {
        Ok(v) => v,
        Err(e) => return s.give_up(&names, &e),
    };
    let tex = view.texture(s);
    gl!(s, glTexImage3D(array, 0, GL_RGBA8 as GLint, 8, 8, 4, 0, rgba, byte, four_layers().as_ptr().cast()));
    let two = view.look(s, 2);
    s.judge(names[0], two == [BLUE; 2], || wrong_pixel(two[0], BLUE));
    if !s.blocked(&names[1..], &names[..1]) {
        let green = solid_bytes(GREEN, 16);
        gl!(s, glTexSubImage3D(array, 0, 4, 4, 2, 4, 4, 1, rgba, byte, green.as_ptr().cast()));
        let (two, three) = (view.look(s, 2), view.look(s, 3));
        s.judge(names[1], two == [BLUE, GREEN] && three == [RED; 2], || {
            format!("layer 2 shows {two:?} and layer 3 {three:?}")
        });
        s.canvas();
        s.paint(BLUE_F, 0.0);
        gl!(s, glCopyTexSubImage3D(array, 0, 4, 4, 3, 2, 2, 4, 4));
        let three = view.look(s, 3);
        s.judge(names[2], three == [RED, BLUE], || format!("layer 3 shows {three:?}"));

        let mut fbo = 0;
        unsafe {
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
        }
        gl!(s, glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, 0, 1));
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        let p = if status == GL_FRAMEBUFFER_COMPLETE { s.pixel(5, 5) } else { BLACK };
        s.judge(names[3], p == GREEN, || format!("status 0x{status:x}, layer 1 shows {p:?}"));
        s.hide(fbo);
    }
    view.forget(s, tex);
}

fn compressed_layers(s: &mut Sweep) {
    let names = ["glCompressedTexImage3D", "glCompressedTexSubImage3D"];
    let array = GL_TEXTURE_2D_ARRAY;
    let (Some((format, red, red_shown)), Some((_, green, green_shown))) =
        (compressed_block(s, false), compressed_block(s, true))
    else {
        let zeros = [0u8; 64];
        gl!(s, glCompressedTexImage3D(array, 0, 0x1234, 8, 8, 2, 0, 64, zeros.as_ptr().cast()));
        s.judge_error(names[0], &[GL_INVALID_ENUM]);
        gl!(s, glCompressedTexSubImage3D(array, 0, 0, 0, 0, 4, 4, 1, 0x1234, 8, zeros.as_ptr().cast()));
        s.judge_error(names[1], &[GL_INVALID_ENUM, GL_INVALID_OPERATION]);
        return;
    };
    let view = match Viewer::new(s, array) {
        Ok(v) => v,
        Err(e) => return s.give_up(&names, &e),
    };
    let tex = view.texture(s);
    let eight = red.repeat(8);
    gl!(s, glCompressedTexImage3D(array, 0, format, 8, 8, 2, 0, eight.len() as GLsizei, eight.as_ptr().cast()));
    let one = view.look(s, 1);
    s.judge(names[0], one.iter().all(|&p| near(p, red_shown)), || wrong_pixel(one[0], red_shown));
    if !s.blocked(&names[1..], &names[..1]) {
        let len = green.len() as GLsizei;
        gl!(s, glCompressedTexSubImage3D(array, 0, 4, 4, 1, 4, 4, 1, format, len, green.as_ptr().cast()));
        let (zero, one) = (view.look(s, 0), view.look(s, 1));
        let right = zero.iter().all(|&p| near(p, red_shown)) && near(one[0], red_shown) && near(one[1], green_shown);
        s.judge(names[1], right, || format!("layer 0 shows {zero:?} and layer 1 {one:?}"));
    }
    view.forget(s, tex);
}

fn storage(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glTexStorage2D", "glTexStorage3D"];
    if !s.due(names[0]) {
        return;
    }
    let (flat, volume, rgba, byte) = (GL_TEXTURE_2D, GL_TEXTURE_3D, GL_RGBA, GL_UNSIGNED_BYTE);
    let (mut tex, green) = (0, solid_bytes(GREEN, 16));
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(flat, tex);
    }
    // Storage is there for good, so asking for it twice is wrong.
    gl!(s, glTexStorage2D(flat, 2, GL_RGBA8, 8, 8));
    s.judge(names[0], true, String::new);
    gl!(s, glTexStorage2D(flat, 2, GL_RGBA8, 8, 8));
    s.judge_error(names[0], &[GL_INVALID_OPERATION]);
    if s.fine(names[0]) {
        unsafe { (gl.tex_sub_image_2d)(flat, 1, 0, 0, 4, 4, rgba, byte, green.as_ptr().cast()) };
        let got = s.texels(tex, 1, [(1, 1), (2, 2)]);
        s.judge(names[0], got == [GREEN; 2], || format!("level 1 shows {got:?}"));
    }
    unsafe { (gl.delete_textures)(1, &tex) };

    let view = match Viewer::new(s, volume) {
        Ok(v) => v,
        Err(e) => return s.give_up(&names[1..], &e),
    };
    let tex = view.texture(s);
    gl!(s, glTexStorage3D(volume, 1, GL_RGBA8, 8, 8, 4));
    s.judge(names[1], true, String::new);
    gl!(s, glTexStorage3D(volume, 1, GL_RGBA8, 8, 8, 4));
    s.judge_error(names[1], &[GL_INVALID_OPERATION]);
    if s.fine(names[1]) && s.fine("glTexSubImage3D") {
        gl!(s, glTexSubImage3D(volume, 0, 0, 0, 0, 8, 8, 4, rgba, byte, four_layers().as_ptr().cast()));
        let one = view.look(s, 1);
        s.judge(names[1], one == [GREEN; 2], || format!("slice 1 shows {:?}", one[0]));
    }
    view.forget(s, tex);
}

fn targets(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glGetFragDataLocation", "glDrawBuffers", "glReadBuffer"];
    let fs = "layout(location = 0) out vec4 first; layout(location = 1) out vec4 second;
void main() { first = vec4(0.0, 1.0, 0.0, 1.0); second = vec4(0.0, 0.0, 1.0, 1.0); }";
    let prog = match program3(s, QUAD_VS, fs, &[(0, "aPos")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let at = [c"first", c"second", c"none"].map(|n| gl!(s, glGetFragDataLocation(prog, n.as_ptr())));
    s.judge(names[0], at == [0, 1, -1], || format!("{at:?}, not [0, 1, -1]"));

    let (a, b) = (GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1);
    let mut t = [0u32; 2];
    unsafe { (gl.gen_textures)(2, t.as_mut_ptr()) };
    for tex in t {
        let (target, rgba, byte) = (GL_TEXTURE_2D, GL_RGBA, GL_UNSIGNED_BYTE);
        let red = solid_bytes(RED, (SIZE * SIZE) as usize);
        unsafe {
            (gl.bind_texture)(target, tex);
            (gl.tex_image_2d)(target, 0, rgba as GLint, SIZE, SIZE, 0, rgba, byte, red.as_ptr().cast());
        }
    }
    let both = |s: &Sweep| t.map(|tex| s.texels(tex, 0, [(8, 8), (8, 8)])[0]);
    // A framebuffer with both textures.
    let make = |s: &Sweep| {
        let fbo = s.show(GL_TEXTURE_2D, t[0], 0);
        unsafe { (s.ctx.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, b, GL_TEXTURE_2D, t[1], 0) };
        fbo
    };
    let fbo = make(s);
    gl!(s, glDrawBuffers(2, [a, b].as_ptr()));
    unsafe { (gl.use_program)(prog) };
    s.fill();
    let first = both(s);
    // Now only the second one is on, so the first one keeps its picture.
    unsafe { (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo) };
    gl!(s, glDrawBuffers(2, [GL_NONE, b].as_ptr()));
    s.clear(RED_F);
    let second = both(s);
    s.judge(names[1], first == [GREEN, BLUE] && second == [GREEN, RED], || {
        format!("the targets show {first:?}, then {second:?}")
    });
    s.hide(fbo);

    for (tex, color) in [(t[0], GREEN_F), (t[1], BLUE_F)] {
        let fbo = s.show(GL_TEXTURE_2D, tex, 0);
        s.clear(color);
        s.hide(fbo);
    }
    let fbo = make(s);
    gl!(s, glReadBuffer(b));
    let p = s.pixel(8, 8);
    s.judge(names[2], p == BLUE, || wrong_pixel(p, BLUE));
    s.hide(fbo);
    unsafe {
        (gl.delete_textures)(2, t.as_ptr());
        (gl.delete_program)(prog);
    }
}

fn clears(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let color = 0x1800; // GL_COLOR
    gl!(s, glClearBufferfv(color, 0, GREEN_F.as_ptr()));
    let p = s.pixel(8, 8);
    s.judge("glClearBufferfv", p == GREEN, || wrong_pixel(p, GREEN));

    // Targets of whole numbers, with and without a sign.
    for (name, format, kind, value) in [
        ("glClearBufferiv", 0x8D8E, GL_INT, [-5, 6, -7, 8]),
        ("glClearBufferuiv", 0x8D7C, GL_UNSIGNED_INT, [5, 60, 70, 250]),
    ] {
        let (mut tex, integer) = (0, 0x8D99); // GL_RGBA_INTEGER
        let upload = if kind == GL_INT { GL_BYTE } else { GL_UNSIGNED_BYTE };
        unsafe {
            (gl.gen_textures)(1, &mut tex);
            (gl.bind_texture)(GL_TEXTURE_2D, tex);
            (gl.tex_image_2d)(GL_TEXTURE_2D, 0, format, 4, 4, 0, integer, upload, std::ptr::null());
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
        }
        let fbo = s.show(GL_TEXTURE_2D, tex, 0);
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status == GL_FRAMEBUFFER_COMPLETE {
            if kind == GL_INT {
                gl!(s, glClearBufferiv(color, 0, value.as_ptr()));
            } else {
                gl!(s, glClearBufferuiv(color, 0, value.map(|v| v as u32).as_ptr()));
            }
            let mut got = [UNSET; 4];
            unsafe { (gl.read_pixels)(1, 1, 1, 1, integer, kind, got.as_mut_ptr().cast()) };
            s.judge(name, got == value, || format!("the target has {got:?}, not {value:?}"));
        } else {
            s.give_up(&[name], &format!("no framebuffer of whole numbers (0x{status:x})"));
        }
        s.hide(fbo);
        unsafe { (gl.delete_textures)(1, &tex) };
    }

    // Depth 0.25 and stencil 3, seen through what still passes the tests.
    let mut rb = 0;
    let (target, at) = (GL_RENDERBUFFER, GL_DEPTH_STENCIL_ATTACHMENT);
    unsafe {
        (gl.gen_renderbuffers)(1, &mut rb);
        (gl.bind_renderbuffer)(target, rb);
        (gl.renderbuffer_storage)(target, GL_DEPTH24_STENCIL8, SIZE, SIZE);
        (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, at, target, rb);
        // With the stencil at 7 and the depth at 1 the first draw would pass.
        (gl.clear_stencil)(7);
        (gl.clear)(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        (gl.clear_stencil)(0);
    }
    s.canvas();
    gl!(s, glClearBufferfi(GL_DEPTH_STENCIL, 0, 0.25, 3));
    let both = GL_FRONT_AND_BACK;
    unsafe {
        (gl.enable)(GL_DEPTH_TEST);
        (gl.enable)(GL_STENCIL_TEST);
        (gl.depth_func)(GL_LESS);
        (gl.depth_mask)(GL_FALSE);
        (gl.stencil_func_separate)(both, GL_EQUAL, 3, 0xFF);
    }
    s.paint(RED_F, 0.0); // depth 0.5, behind
    let behind = s.pixel(8, 8);
    s.paint(GREEN_F, -0.75); // depth 0.125, in front
    let front = s.pixel(8, 8);
    s.judge("glClearBufferfi", (behind, front) == (BLACK, GREEN), || {
        format!("{behind:?} for a square behind the depth, {front:?} for one before it")
    });
    unsafe {
        (gl.disable)(GL_DEPTH_TEST);
        (gl.disable)(GL_STENCIL_TEST);
        (gl.stencil_func_separate)(both, GL_ALWAYS, 0, !0);
        (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, at, target, 0);
        (gl.delete_renderbuffers)(1, &rb);
    }
}

fn blits(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (target, rgba, byte, complete) = (GL_TEXTURE_2D, GL_RGBA, GL_UNSIGNED_BYTE, GL_FRAMEBUFFER_COMPLETE);
    let mut tex = 0;
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
        (gl.tex_image_2d)(target, 0, rgba as GLint, SIZE, SIZE, 0, rgba, byte, std::ptr::null());
    }
    // The green left half of the picture goes to the right half of another one.
    s.paint(RED_F, 0.0);
    unsafe { (gl.viewport)(0, 0, SIZE / 2, SIZE) };
    s.paint(GREEN_F, 0.0);
    let other = s.show(target, tex, 0);
    s.clear([0.0; 4]);
    unsafe { (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, s.fbo) };
    gl!(s, glBlitFramebuffer(0, 0, 8, 16, 8, 0, 16, 16, GL_COLOR_BUFFER_BIT, GL_NEAREST));
    unsafe { (gl.bind_framebuffer)(GL_FRAMEBUFFER, other) };
    let got = [s.pixel(3, 8), s.pixel(12, 8)];
    s.judge("glBlitFramebuffer", got == [BLACK, GREEN], || format!("the picture shows {got:?}"));

    if s.due("glGetInternalformativ") {
        let (mut count, mut most) = ([UNSET; 4], [UNSET; 4]);
        gl!(s, glGetInternalformativ(GL_RENDERBUFFER, GL_RGBA8, 0x9380, 1, count.as_mut_ptr()));
        gl!(s, glGetInternalformativ(GL_RENDERBUFFER, GL_RGBA8, 0x80A9, 1, most.as_mut_ptr()));
        s.judge("glGetInternalformativ", count[0] >= 1 && most[0] >= 4, || {
            format!("{} counts of samples, the largest is {}", count[0], most[0])
        });
    }
    // Four samples per pixel, resolved by a blit.
    let (mut rb, mut samples) = (0, UNSET);
    unsafe {
        (gl.gen_renderbuffers)(1, &mut rb);
        (gl.bind_renderbuffer)(GL_RENDERBUFFER, rb);
    }
    gl!(s, glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, SIZE, SIZE));
    gl!(s, glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &mut samples));
    if !s.fine("glGetRenderbufferParameteriv") {
        samples = 4;
    }
    let ms = s.show(target, 0, 0);
    let status = unsafe {
        (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
        (gl.check_framebuffer_status)(GL_FRAMEBUFFER)
    };
    let mut p = BLUE;
    if status == complete && s.fine("glBlitFramebuffer") {
        s.clear(BLUE_F);
        unsafe { (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, other) };
        gl!(s, glBlitFramebuffer(0, 0, SIZE, SIZE, 0, 0, SIZE, SIZE, GL_COLOR_BUFFER_BIT, GL_NEAREST));
        unsafe { (gl.bind_framebuffer)(GL_FRAMEBUFFER, other) };
        p = s.pixel(3, 3);
    }
    s.judge("glRenderbufferStorageMultisample", status == complete && samples >= 4 && p == BLUE, || {
        format!("status 0x{status:x}, {samples} samples, the picture shows {p:?}")
    });

    // Nothing can be seen of an invalidation. A wrong target has to be refused.
    if s.due("glInvalidateFramebuffer") {
        let color = GL_COLOR_ATTACHMENT0;
        unsafe { (gl.bind_framebuffer)(GL_FRAMEBUFFER, other) };
        gl!(s, glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &color));
        s.judge("glInvalidateFramebuffer", true, String::new);
        gl!(s, glInvalidateFramebuffer(0x1234, 1, &color));
        s.judge_error("glInvalidateFramebuffer", &[GL_INVALID_ENUM]);
        gl!(s, glInvalidateSubFramebuffer(GL_FRAMEBUFFER, 1, &color, 0, 0, 4, 4));
        s.judge("glInvalidateSubFramebuffer", true, String::new);
        gl!(s, glInvalidateSubFramebuffer(0x1234, 1, &color, 0, 0, 4, 4));
        s.judge_error("glInvalidateSubFramebuffer", &[GL_INVALID_ENUM]);
    }
    s.hide(ms);
    s.hide(other);
    unsafe {
        (gl.delete_renderbuffers)(1, &rb);
        (gl.delete_textures)(1, &tex);
    }
}

fn binaries(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glProgramParameteri", "glGetProgramBinary", "glProgramBinary"];
    if !s.due(names[0]) {
        return;
    }
    let prog = match s.program(SOLID_VS, SOLID_FS, &[(0, "aPos")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let info = |s: &Sweep, p: GLuint, what: GLenum| {
        let mut v = UNSET;
        unsafe { (s.ctx.gl.get_programiv)(p, what, &mut v) };
        v
    };
    let retrievable = 0x8257; // GL_PROGRAM_BINARY_RETRIEVABLE_HINT
    gl!(s, glProgramParameteri(prog, retrievable, 1));
    unsafe { (gl.link_program)(prog) };
    let hint = info(s, prog, retrievable);
    s.judge(names[0], hint == 1, || format!("the hint is {hint}, not 1"));

    let copy = unsafe { (gl.create_program)() };
    let (mut len, mut format) = (UNSET, 0);
    if s.int(0x87FE) > 0 {
        let size = info(s, prog, 0x8741).clamp(0, 1 << 24); // GL_PROGRAM_BINARY_LENGTH
        let mut data = vec![0u8; size as usize + 16];
        gl!(s, glGetProgramBinary(prog, size, &mut len, &mut format, data.as_mut_ptr().cast()));
        s.judge(names[1], len > 0 && len <= size, || format!("{len} of {size} bytes"));
        if !s.blocked(&names[2..], &names[1..2]) {
            gl!(s, glProgramBinary(copy, format, data.as_ptr().cast(), len));
            let linked = info(s, copy, GL_LINK_STATUS);
            if linked == 1 {
                unsafe {
                    (gl.use_program)(copy);
                    (gl.uniform4fv)(gl.uloc(copy, c"uColor"), 1, GREEN_F.as_ptr());
                }
                s.fill();
            }
            let p = s.pixel(8, 8);
            s.judge(names[2], linked == 1 && p == GREEN, || format!("status {linked}, the picture shows {p:?}"));
        }
    } else {
        // A driver may offer no format. Then both have to say so.
        let mut data = [0u8; 64];
        gl!(s, glGetProgramBinary(prog, 64, &mut len, &mut format, data.as_mut_ptr().cast()));
        s.judge_error(names[1], &[GL_INVALID_OPERATION]);
        gl!(s, glProgramBinary(copy, 0x1234, data.as_ptr().cast(), 64));
        s.judge_error(names[2], &[GL_INVALID_ENUM, GL_INVALID_OPERATION]);
    }
    unsafe {
        (gl.use_program)(s.solid.prog);
        (gl.delete_program)(prog);
        (gl.delete_program)(copy);
    }
}
