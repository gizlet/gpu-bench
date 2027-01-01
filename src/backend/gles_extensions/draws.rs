//! Extensions that are about vertices, draws and everything around them:
//! buffers, queries, programs, messages.

use super::*;
use std::time::{Duration, Instant};

pub(super) const CHECKS: &[Check] = &[
    ("GL_OES_element_index_uint", 20, large_indices),
    ("GL_OES_vertex_array_object", 20, vertex_arrays),
    ("GL_OES_vertex_half_float", 20, half_floats),
    ("GL_OES_mapbuffer", 20, mapped),
    ("GL_EXT_map_buffer_range", 20, mapped_in_part),
    ("GL_EXT_buffer_storage", 31, mapped_for_good),
    ("GL_EXT_draw_instanced", 20, numbered_instances),
    ("GL_EXT_instanced_arrays", 20, a_color_for_each_instance),
    ("GL_EXT_base_instance", 30, from_the_third_instance),
    ("GL_EXT_draw_elements_base_vertex", 20, from_the_fifth_vertex),
    ("GL_OES_draw_elements_base_vertex", 20, from_the_fifth_vertex),
    ("GL_EXT_multi_draw_arrays", 20, many_at_once),
    ("GL_EXT_multi_draw_indirect", 31, many_from_a_buffer),
    ("GL_EXT_primitive_bounding_box", 31, bounding_box),
    ("GL_OES_primitive_bounding_box", 31, bounding_box),
    ("GL_EXT_occlusion_query_boolean", 20, anything_visible),
    ("GL_EXT_disjoint_timer_query", 20, timed),
    ("GL_NV_conditional_render", 30, only_if_visible),
    ("GL_APPLE_sync", 20, fences),
    ("GL_KHR_debug", 20, messages),
    ("GL_EXT_debug_label", 20, labels),
    ("GL_KHR_context_flush_control", 20, flush_behavior),
    ("GL_KHR_robustness", 20, limited_reads),
    ("GL_EXT_robustness", 20, limited_reads),
    ("GL_KHR_parallel_shader_compile", 20, compiled_in_the_background),
    ("GL_OES_get_program_binary", 20, binary),
    ("GL_EXT_separate_shader_objects", 20, mixed_programs),
];

/// Four points in one place, which draw nothing.
const NOTHING: [f32; 8] = [5.0; 8];

/// A program that paints green.
fn green(r: &Rig) -> Result<GLuint, String> {
    r.filling(100, "", "", "color = vec4(0.0, 1.0, 0.0, 1.0);")
}

/// Uses a program, and floats in the buffer that is bound for its first attribute.
fn prepare(r: &Rig, prog: GLuint, offset: usize) {
    r.canvas();
    unsafe {
        (r.gl.use_program)(prog);
        (r.gl.enable_vertex_attrib_array)(0);
        (r.gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, offset as *const c_void);
    }
}

/// The strip in the buffer that is bound shows up.
fn draws_strip(r: &Rig, offset: usize) -> Outcome {
    prepare(r, green(r)?, offset);
    unsafe { (r.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4) };
    same(r.pixel(8, 8), GREEN)
}

fn large_indices(r: &Rig) -> Outcome {
    let mut vertices = vec![5.0f32; 65_536 * 2];
    vertices.extend(STRIP);
    r.buffer(GL_ARRAY_BUFFER, &vertices);
    r.buffer(GL_ELEMENT_ARRAY_BUFFER, &[65_536u32, 65_537, 65_538, 65_539]);
    prepare(r, green(r)?, 0);
    unsafe { (r.gl.draw_elements)(GL_TRIANGLE_STRIP, 4, GL_UNSIGNED_INT, std::ptr::null()) };
    same(r.pixel(8, 8), GREEN)
}

/// Each array remembers a buffer of its own.
fn vertex_arrays(r: &Rig) -> Outcome {
    let gen = cmd!(r, "glGenVertexArrays", (GLsizei, *mut GLuint));
    let bind = cmd!(r, "glBindVertexArray", (GLuint));
    let is = cmd!(r, "glIsVertexArray", (GLuint) -> GLboolean);
    let delete = cmd!(r, "glDeleteVertexArrays", (GLsizei, *const GLuint));
    let prog = green(r)?;
    let mut arrays = [0; 2];
    unsafe { gen(2, arrays.as_mut_ptr()) };
    for (array, data) in arrays.into_iter().zip([STRIP, NOTHING]) {
        unsafe { bind(array) };
        r.buffer(GL_ARRAY_BUFFER, &data);
        prepare(r, prog, 0);
    }
    for (array, want) in arrays.into_iter().zip([GREEN, BLACK]) {
        r.canvas();
        unsafe {
            bind(array);
            (r.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
        }
        same(r.pixel(8, 8), want)?;
    }
    let states = unsafe {
        let before = is(arrays[0]);
        bind(0);
        delete(2, arrays.as_ptr());
        [before, is(arrays[0])]
    };
    so(states == [1, 0], || format!("glIsVertexArrayOES says {states:?} before and after deleting it"))
}

fn half_floats(r: &Rig) -> Outcome {
    r.buffer(GL_ARRAY_BUFFER, &STRIP.map(|v| if v > 0.0 { 0x3C00u16 } else { 0xBC00 }));
    prepare(r, green(r)?, 0);
    unsafe {
        (r.gl.vertex_attrib_pointer)(0, 2, 0x8D61, GL_FALSE, 0, std::ptr::null());
        (r.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
    }
    same(r.pixel(8, 8), GREEN)
}

/// Writes the strip to an address that the driver gave.
fn write_strip(p: *mut c_void) -> Outcome {
    so(p as usize >= 0x1_0000, || "no address".into())?;
    unsafe { std::ptr::copy_nonoverlapping(STRIP.as_ptr(), p.cast(), STRIP.len()) };
    Ok(())
}

fn mapped(r: &Rig) -> Outcome {
    let map = cmd!(r, "glMapBuffer", (GLenum, GLenum) -> *mut c_void);
    let unmap = cmd!(r, "glUnmapBuffer", (GLenum) -> GLboolean);
    r.buffer(GL_ARRAY_BUFFER, &NOTHING);
    write_strip(unsafe { map(GL_ARRAY_BUFFER, 0x88B9) })?;
    so(unsafe { unmap(GL_ARRAY_BUFFER) } == 1, || "the contents are lost".into())?;
    draws_strip(r, 0)
}

fn mapped_in_part(r: &Rig) -> Outcome {
    let map = cmd!(r, "glMapBufferRange", (GLenum, GLintptr, GLsizeiptr, GLbitfield) -> *mut c_void);
    let flush = cmd!(r, "glFlushMappedBufferRange", (GLenum, GLintptr, GLsizeiptr));
    let p = (r.ctx.load)(c"glUnmapBufferOES");
    so(!p.is_null(), || "glUnmapBufferOES is missing".into())?;
    let unmap: unsafe extern "system" fn(GLenum) -> GLboolean = unsafe { std::mem::transmute(p) };
    r.buffer(GL_ARRAY_BUFFER, &[NOTHING; 3].concat());
    let write_invalidate_flush = 0x2 | 0x4 | 0x10;
    write_strip(unsafe { map(GL_ARRAY_BUFFER, 32, 32, write_invalidate_flush) })?;
    unsafe {
        flush(GL_ARRAY_BUFFER, 0, 32);
        unmap(GL_ARRAY_BUFFER);
    }
    draws_strip(r, 32)
}

/// The buffer stays mapped while the GPU reads it.
fn mapped_for_good(r: &Rig) -> Outcome {
    let store = cmd!(r, "glBufferStorage", (GLenum, GLsizeiptr, *const c_void, GLbitfield));
    let map = core!(r, "glMapBufferRange", (GLenum, GLintptr, GLsizeiptr, GLbitfield) -> *mut c_void);
    let write_persistent_coherent = 0x2 | 0x40 | 0x80;
    let mut b = 0;
    let p = unsafe {
        (r.gl.gen_buffers)(1, &mut b);
        (r.gl.bind_buffer)(GL_ARRAY_BUFFER, b);
        store(GL_ARRAY_BUFFER, 32, NOTHING.as_ptr().cast(), write_persistent_coherent);
        map(GL_ARRAY_BUFFER, 0, 32, write_persistent_coherent)
    };
    so(p as usize >= 0x1_0000, || "no address".into())?;
    prepare(r, green(r)?, 0);
    unsafe { (r.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4) };
    same(r.pixel(8, 8), BLACK)?;
    write_strip(p)?;
    unsafe { (r.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4) };
    same(r.pixel(8, 8), GREEN)
}

/// A program that puts a strip on the left or the right half, and colors it.
fn halves(r: &Rig, extensions: &str, side: &str, color: &str) -> Result<GLuint, String> {
    r.program(
        &format!(
            "#version 100\n{extensions}attribute vec2 aPos; attribute vec4 aMore; varying vec4 c;
void main() {{ c = {color}; gl_Position = vec4(aPos.x * 0.5 - 0.5 + {side}, aPos.y, 0.0, 1.0); }}"
        ),
        "#version 100\nprecision mediump float; varying vec4 c; void main() { gl_FragColor = c; }",
    )
}

fn shows_halves(r: &Rig, left: [u8; 4], right: [u8; 4]) -> Outcome {
    same(r.pixel(3, 8), left)?;
    same(r.pixel(12, 8), right)
}

fn numbered_instances(r: &Rig) -> Outcome {
    let draw = cmd!(r, "glDrawArraysInstanced", (GLenum, GLint, GLsizei, GLsizei));
    let id = "float(gl_InstanceIDEXT)";
    let prog = halves(r, &r.on(), id, &format!("vec4(0.0, 1.0 - {id}, {id}, 1.0)"))?;
    r.buffer(GL_ARRAY_BUFFER, &STRIP);
    prepare(r, prog, 0);
    unsafe { draw(GL_TRIANGLE_STRIP, 0, 4, 2) };
    shows_halves(r, GREEN, BLUE)
}

/// Colors for the instances as the second attribute, whose blue says which side it is.
fn instance_colors(r: &Rig, colors: &[[u8; 4]]) -> Outcome {
    let prog = halves(r, "", "aMore.b", "aMore")?;
    r.buffer(GL_ARRAY_BUFFER, &STRIP);
    prepare(r, prog, 0);
    r.buffer(GL_ARRAY_BUFFER, colors);
    unsafe {
        (r.gl.enable_vertex_attrib_array)(1);
        (r.gl.vertex_attrib_pointer)(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, std::ptr::null());
    }
    Ok(())
}

fn a_color_for_each_instance(r: &Rig) -> Outcome {
    let divisor = cmd!(r, "glVertexAttribDivisor", (GLuint, GLuint));
    let draw = cmd!(r, "glDrawArraysInstanced", (GLenum, GLint, GLsizei, GLsizei));
    instance_colors(r, &[GREEN, BLUE])?;
    unsafe {
        divisor(1, 1);
        draw(GL_TRIANGLE_STRIP, 0, 4, 2);
    }
    shows_halves(r, GREEN, BLUE)
}

fn from_the_third_instance(r: &Rig) -> Outcome {
    let divisor = core!(r, "glVertexAttribDivisor", (GLuint, GLuint));
    let draw = cmd!(r, "glDrawArraysInstancedBaseInstance", (GLenum, GLint, GLsizei, GLsizei, GLuint));
    instance_colors(r, &[RED, RED, GREEN, BLUE])?;
    unsafe {
        divisor(1, 1);
        draw(GL_TRIANGLE_STRIP, 0, 4, 2, 2);
    }
    shows_halves(r, GREEN, BLUE)
}

fn from_the_fifth_vertex(r: &Rig) -> Outcome {
    let draw = cmd!(r, "glDrawElementsBaseVertex", (GLenum, GLsizei, GLenum, *const c_void, GLint));
    let prog = green(r)?;
    r.buffer(GL_ARRAY_BUFFER, &[NOTHING, STRIP].concat());
    r.buffer(GL_ELEMENT_ARRAY_BUFFER, &[0u16, 1, 2, 3]);
    prepare(r, prog, 0);
    unsafe { draw(GL_TRIANGLE_STRIP, 4, GL_UNSIGNED_SHORT, std::ptr::null(), 4) };
    same(r.pixel(8, 8), GREEN)
}

/// A strip for the left quarter and one for the right quarter, with nothing between them.
fn two_strips(r: &Rig) -> Outcome {
    let strip = |from: f32, to: f32| [from, -1.0, to, -1.0, from, 1.0, to, 1.0];
    r.buffer(GL_ARRAY_BUFFER, &[strip(-1.0, -0.5), NOTHING, strip(0.5, 1.0)].concat());
    prepare(r, green(r)?, 0);
    Ok(())
}

fn shows_two_strips(r: &Rig) -> Outcome {
    for (x, want) in [(1, GREEN), (8, BLACK), (14, GREEN)] {
        same(r.pixel(x, 8), want)?;
    }
    Ok(())
}

fn many_at_once(r: &Rig) -> Outcome {
    let arrays = cmd!(r, "glMultiDrawArrays", (GLenum, *const GLint, *const GLsizei, GLsizei));
    let elements = cmd!(r, "glMultiDrawElements", (GLenum, *const GLsizei, GLenum, *const *const c_void, GLsizei));
    two_strips(r)?;
    unsafe { arrays(GL_TRIANGLE_STRIP, [0, 8].as_ptr(), [4, 4].as_ptr(), 2) };
    shows_two_strips(r)?;
    r.canvas();
    r.buffer(GL_ELEMENT_ARRAY_BUFFER, &[0u16, 1, 2, 3, 8, 9, 10, 11]);
    let offsets = [std::ptr::null(), 8 as *const c_void];
    unsafe { elements(GL_TRIANGLE_STRIP, [4, 4].as_ptr(), GL_UNSIGNED_SHORT, offsets.as_ptr(), 2) };
    shows_two_strips(r)
}

fn many_from_a_buffer(r: &Rig) -> Outcome {
    let arrays = cmd!(r, "glMultiDrawArraysIndirect", (GLenum, *const c_void, GLsizei, GLsizei));
    let elements = cmd!(r, "glMultiDrawElementsIndirect", (GLenum, GLenum, *const c_void, GLsizei, GLsizei));
    // In OpenGL ES 3.1 indirect draws need a vertex array of their own.
    let gen = r.gl.gen_vertex_arrays.ok_or("glGenVertexArrays is missing")?;
    let bind = r.gl.bind_vertex_array.ok_or("glBindVertexArray is missing")?;
    let mut array = 0;
    unsafe {
        gen(1, &mut array);
        bind(array);
    }
    two_strips(r)?;
    let indirect = 0x8F3F;
    r.buffer(indirect, &[4u32, 1, 0, 0, 77, 4, 1, 8, 0, 77]);
    unsafe { arrays(GL_TRIANGLE_STRIP, std::ptr::null(), 2, 20) };
    shows_two_strips(r)?;
    r.canvas();
    r.buffer(GL_ELEMENT_ARRAY_BUFFER, &[0u16, 1, 2, 3]);
    r.buffer(indirect, &[4u32, 1, 0, 0, 0, 4, 1, 0, 8, 0]);
    unsafe { elements(GL_TRIANGLE_STRIP, GL_UNSIGNED_SHORT, std::ptr::null(), 2, 0) };
    shows_two_strips(r)
}

fn bounding_box(r: &Rig) -> Outcome {
    let set = cmd!(r, "glPrimitiveBoundingBox", (f32, f32, f32, f32, f32, f32, f32, f32));
    let get = core!(r, "glGetFloatv", (GLenum, *mut GLfloat));
    let want = [-1.0f32, -1.0, 0.0, 1.0, 1.0, 0.5, 0.25, 2.0];
    let mut got = [77.0f32; 8];
    unsafe {
        set(want[0], want[1], want[2], want[3], want[4], want[5], want[6], want[7]);
        get(0x92BE, got.as_mut_ptr());
    }
    so(got == want, || format!("the box is {got:?}, not {want:?}"))?;
    r.paint(GREEN_F, 0.0)?;
    same(r.pixel(8, 8), GREEN)
}

// ---- Queries ----

type Begin = unsafe extern "system" fn(GLenum, GLuint);
type End = unsafe extern "system" fn(GLenum);
type Get = unsafe extern "system" fn(GLuint, GLenum, *mut GLuint);

struct Queries {
    begin: Begin,
    end: End,
    get: Get,
    ids: [GLuint; 2],
}

const RESULT: GLenum = 0x8866;
const AVAILABLE: GLenum = 0x8867;

impl Queries {
    /// The commands of the extension, or those of OpenGL ES 3.0.
    fn new(r: &Rig, extension: bool) -> Result<Self, String> {
        let find = |name: &str| r.address(name, extension);
        let mut ids = [0; 2];
        unsafe {
            let gen: unsafe extern "system" fn(GLsizei, *mut GLuint) = std::mem::transmute(find("glGenQueries")?);
            gen(2, ids.as_mut_ptr());
            Ok(Self {
                begin: std::mem::transmute::<*const c_void, Begin>(find("glBeginQuery")?),
                end: std::mem::transmute::<*const c_void, End>(find("glEndQuery")?),
                get: std::mem::transmute::<*const c_void, Get>(find("glGetQueryObjectuiv")?),
                ids,
            })
        }
    }

    /// Waits for a result without holding up anything for good.
    fn wait(&self, r: &Rig, id: GLuint) -> Outcome {
        unsafe { (r.gl.flush)() };
        let start = Instant::now();
        loop {
            let mut ready = 0;
            unsafe { (self.get)(id, AVAILABLE, &mut ready) };
            if ready == 1 {
                return Ok(());
            }
            so(start.elapsed() < Duration::from_secs(3), || "the result never comes".into())?;
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Draws something that is visible, and something that is not, with a query around each.
    fn seen_and_hidden(&self, r: &Rig) -> Outcome {
        let passed = 0x8C2F; // GL_ANY_SAMPLES_PASSED
        for (i, id) in self.ids.into_iter().enumerate() {
            unsafe {
                if i == 1 {
                    (r.gl.enable)(GL_SCISSOR_TEST);
                    (r.gl.scissor)(SIZE, SIZE, 1, 1);
                }
                (self.begin)(passed, id);
            }
            r.paint(BLUE_F, 0.0)?;
            unsafe { (self.end)(passed) };
        }
        unsafe { (r.gl.disable)(GL_SCISSOR_TEST) };
        r.canvas();
        Ok(())
    }
}

fn anything_visible(r: &Rig) -> Outcome {
    let q = Queries::new(r, true)?;
    q.seen_and_hidden(r)?;
    let mut got = [77; 2];
    for (id, got) in q.ids.into_iter().zip(&mut got) {
        q.wait(r, id)?;
        unsafe { (q.get)(id, RESULT, got) };
    }
    so(got == [1, 0], || format!("{got:?} for something visible and something hidden"))
}

fn timed(r: &Rig) -> Outcome {
    let q = Queries::new(r, true)?;
    let now = cmd!(r, "glQueryCounter", (GLuint, GLenum));
    let about = cmd!(r, "glGetQueryiv", (GLenum, GLenum, *mut GLint));
    let long = cmd!(r, "glGetQueryObjectui64v", (GLuint, GLenum, *mut u64));
    let (elapsed, timestamp, bits) = (0x88BF, 0x8E28, 0x8864);
    let work = |r: &Rig| (0..50).try_for_each(|_| r.paint(GREEN_F, 0.0));
    unsafe { (q.begin)(elapsed, q.ids[0]) };
    work(r)?;
    unsafe { (q.end)(elapsed) };
    q.wait(r, q.ids[0])?;
    let mut time = 0;
    unsafe { long(q.ids[0], RESULT, &mut time) };
    so((1..3_000_000_000).contains(&time), || format!("fifty draws took {time} ns"))?;
    // Time stamps are optional: a counter without bits means that there are none.
    let mut has = 0;
    unsafe { about(timestamp, bits, &mut has) };
    if has == 0 {
        return Ok(());
    }
    let ids = Queries::new(r, true)?.ids;
    unsafe { now(ids[0], timestamp) };
    work(r)?;
    unsafe { now(ids[1], timestamp) };
    let mut t = [0u64; 2];
    for (id, t) in ids.into_iter().zip(&mut t) {
        q.wait(r, id)?;
        unsafe { long(id, RESULT, t) };
    }
    so(t[0] > 0 && t[1] > t[0] && t[1] - t[0] < 3_000_000_000, || format!("time stamps {t:?} before and after"))
}

fn only_if_visible(r: &Rig) -> Outcome {
    let begin = cmd!(r, "glBeginConditionalRender", (GLuint, GLenum));
    let end = cmd!(r, "glEndConditionalRender", ());
    let q = Queries::new(r, false)?;
    q.seen_and_hidden(r)?;
    for (id, want) in q.ids.into_iter().zip([GREEN, BLACK]) {
        r.canvas();
        unsafe { begin(id, 0x8E13) }; // GL_QUERY_WAIT_NV
        r.paint(GREEN_F, 0.0)?;
        unsafe { end() };
        same(r.pixel(8, 8), want)?;
    }
    Ok(())
}

// ---- Everything else ----

fn fences(r: &Rig) -> Outcome {
    let fence = cmd!(r, "glFenceSync", (GLenum, GLbitfield) -> *mut c_void);
    let wait = cmd!(r, "glClientWaitSync", (*mut c_void, GLbitfield, u64) -> GLenum);
    let is = cmd!(r, "glIsSync", (*mut c_void) -> GLboolean);
    let delete = cmd!(r, "glDeleteSync", (*mut c_void));
    r.paint(GREEN_F, 0.0)?;
    let (sync, status, known) = unsafe {
        let sync = fence(0x9117, 0);
        (sync, wait(sync, 1, 3_000_000_000), is(sync))
    };
    so(!sync.is_null() && known == 1, || "no fence".into())?;
    so([0x911A, 0x911C].contains(&status), || format!("0x{status:x} after a wait for it"))?;
    unsafe { delete(sync) };
    Ok(())
}

static HEARD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

extern "system" fn hear(
    _source: GLenum,
    _kind: GLenum,
    id: GLuint,
    _severity: GLenum,
    _length: GLsizei,
    _message: *const c_char,
    _user: *const c_void,
) {
    HEARD.store(id, std::sync::atomic::Ordering::SeqCst);
}

fn messages(r: &Rig) -> Outcome {
    type Callback = extern "system" fn(GLenum, GLenum, GLuint, GLenum, GLsizei, *const c_char, *const c_void);
    let callback = cmd!(r, "glDebugMessageCallback", (Option<Callback>, *const c_void));
    let insert = cmd!(r, "glDebugMessageInsert", (GLenum, GLenum, GLuint, GLenum, GLsizei, *const c_char));
    let push = cmd!(r, "glPushDebugGroup", (GLenum, GLuint, GLsizei, *const c_char));
    let pop = cmd!(r, "glPopDebugGroup", ());
    let label = cmd!(r, "glObjectLabel", (GLenum, GLuint, GLsizei, *const c_char));
    let get = cmd!(r, "glGetObjectLabel", (GLenum, GLuint, GLsizei, *mut GLsizei, *mut c_char));
    let (buffer, application, other, high) = (0x82E0, 0x824A, 0x8251, 0x9146);
    let mut name = [0u8; 32];
    unsafe {
        label(buffer, r.quad, -1, c"the whole picture".as_ptr());
        get(buffer, r.quad, 32, std::ptr::null_mut(), name.as_mut_ptr().cast());
    }
    so(text(&name) == "the whole picture", || format!("the label is {:?}", text(&name)))?;
    let depth = unsafe {
        push(application, 1, -1, c"a group".as_ptr());
        let inside = r.int(0x826D); // GL_DEBUG_GROUP_STACK_DEPTH
        pop();
        [inside, r.int(0x826D)]
    };
    so(depth == [2, 1], || format!("groups are {depth:?} deep inside and after one"))?;
    unsafe {
        (r.gl.enable)(0x92E0); // GL_DEBUG_OUTPUT
        (r.gl.enable)(0x8242); // GL_DEBUG_OUTPUT_SYNCHRONOUS
        callback(Some(hear), std::ptr::null());
        insert(application, other, 4711, high, -1, c"hello".as_ptr());
        callback(None, std::ptr::null());
    }
    let heard = HEARD.load(std::sync::atomic::Ordering::SeqCst);
    so(heard == 4711, || "a message does not arrive".into())
}

fn labels(r: &Rig) -> Outcome {
    let label = cmd!(r, "glLabelObject", (GLenum, GLuint, GLsizei, *const c_char));
    let get = cmd!(r, "glGetObjectLabel", (GLenum, GLuint, GLsizei, *mut GLsizei, *mut c_char));
    let (buffer, mut length, mut name) = (0x9151, -1, [0u8; 32]);
    unsafe {
        label(buffer, r.quad, 0, c"the whole picture".as_ptr());
        get(buffer, r.quad, 32, &mut length, name.as_mut_ptr().cast());
    }
    so(text(&name) == "the whole picture" && length == 17, || format!("the label is {:?}, {length}", text(&name)))
}

fn flush_behavior(r: &Rig) -> Outcome {
    let got = r.int(0x82FB);
    so(got == 0x82FC, || format!("0x{got:x}, not GL_CONTEXT_RELEASE_BEHAVIOR_FLUSH_KHR"))
}

fn limited_reads(r: &Rig) -> Outcome {
    let status = cmd!(r, "glGetGraphicsResetStatus", () -> GLenum);
    let read = cmd!(r, "glReadnPixels", (i32, i32, i32, i32, GLenum, GLenum, GLsizei, *mut c_void));
    let uniform = cmd!(r, "glGetnUniformfv", (GLuint, GLint, GLsizei, *mut GLfloat));
    r.clear(GREEN_F);
    let mut p = [[77u8; 4]; 2];
    let reset = unsafe {
        read(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, 4, p[0].as_mut_ptr().cast());
        status()
    };
    so(reset == GL_NO_ERROR, || format!("the context was reset (0x{reset:x})"))?;
    same(p[0], GREEN)?;
    so(r.error() == GL_NO_ERROR, || "an error for a buffer that is large enough".into())?;
    unsafe { read(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, 3, p[1].as_mut_ptr().cast()) };
    so(r.error() == 0x0502 && p[1] == [77; 4], || "no error for a buffer that is too small".into())?;
    let prog = r.filling(100, "", "uniform vec4 c;", "color = c;")?;
    let mut v = [0.0f32; 4];
    unsafe {
        (r.gl.use_program)(prog);
        let at = r.gl.uloc(prog, c"c");
        (r.gl.uniform4fv)(at, 1, [1.0f32, 2.0, 3.0, 4.0].as_ptr());
        uniform(prog, at, 16, v.as_mut_ptr());
    }
    so(v == [1.0, 2.0, 3.0, 4.0], || format!("the uniform is {v:?}"))
}

fn compiled_in_the_background(r: &Rig) -> Outcome {
    let threads = cmd!(r, "glMaxShaderCompilerThreads", (GLuint));
    unsafe { threads(2) };
    let got = r.int(0x91B0);
    so(got == 2, || format!("{got} threads, not 2"))?;
    let prog = green(r)?;
    let start = Instant::now();
    loop {
        let mut done = -1;
        unsafe { (r.gl.get_programiv)(prog, 0x91B1, &mut done) }; // GL_COMPLETION_STATUS_KHR
        if done == 1 {
            break;
        }
        so(done == 0 && start.elapsed() < Duration::from_secs(3), || format!("the status stays {done}"))?;
    }
    same(r.shown(prog), GREEN)
}

fn binary(r: &Rig) -> Outcome {
    let get = cmd!(r, "glGetProgramBinary", (GLuint, GLsizei, *mut GLsizei, *mut GLenum, *mut c_void));
    let load = cmd!(r, "glProgramBinary", (GLuint, GLenum, *const c_void, GLint));
    let formats = r.int(0x87FE);
    so(formats >= 1, || "no format for binaries".into())?;
    let prog = green(r)?;
    let (mut size, mut length, mut format) = (0, 0, 0);
    unsafe { (r.gl.get_programiv)(prog, 0x8741, &mut size) };
    so((1..1 << 24).contains(&size), || format!("a program of {size} bytes"))?;
    let mut data = vec![0u8; size as usize];
    unsafe { get(prog, size, &mut length, &mut format, data.as_mut_ptr().cast()) };
    so((1..=size).contains(&length), || format!("{length} of {size} bytes"))?;
    let (second, mut linked) = (unsafe { (r.gl.create_program)() }, 0);
    unsafe {
        load(second, format, data.as_ptr().cast(), length);
        (r.gl.get_programiv)(second, GL_LINK_STATUS, &mut linked);
    }
    so(linked == 1, || "the driver does not take its own program back".into())?;
    same(r.shown(second), GREEN)
}

/// A vertex shader and a fragment shader that were linked one by one.
fn mixed_programs(r: &Rig) -> Outcome {
    let create = cmd!(r, "glCreateShaderProgramv", (GLenum, GLsizei, *const *const c_char) -> GLuint);
    let gen = cmd!(r, "glGenProgramPipelines", (GLsizei, *mut GLuint));
    let bind = cmd!(r, "glBindProgramPipeline", (GLuint));
    let stages = cmd!(r, "glUseProgramStages", (GLuint, GLbitfield, GLuint));
    let uniform = cmd!(r, "glProgramUniform4fv", (GLuint, GLint, GLsizei, *const GLfloat));
    let make = |kind, source: &str| {
        let source = CString::new(source).unwrap();
        let prog = unsafe { create(kind, 1, &source.as_ptr()) };
        let mut linked = 0;
        unsafe { (r.gl.get_programiv)(prog, GL_LINK_STATUS, &mut linked) };
        so(linked == 1, || "a shader on its own does not link".into()).map(|()| prog)
    };
    let on = "#extension GL_EXT_separate_shader_objects : enable\n";
    let vs = format!("#version 100\n{on}attribute vec2 aPos; void main() {{ gl_Position = vec4(aPos, 0.0, 1.0); }}");
    let fs = format!("#version 100\n{on}precision mediump float; uniform vec4 c; void main() {{ gl_FragColor = c; }}");
    let (vs, fs) = (make(GL_VERTEX_SHADER, &vs)?, make(GL_FRAGMENT_SHADER, &fs)?);
    let mut pipeline = 0;
    unsafe {
        (r.gl.use_program)(0);
        gen(1, &mut pipeline);
        stages(pipeline, 1, vs);
        stages(pipeline, 2, fs);
        bind(pipeline);
        uniform(fs, r.gl.uloc(fs, c"c"), 1, GREEN_F.as_ptr());
        (r.gl.bind_buffer)(GL_ARRAY_BUFFER, r.quad);
        let place = (r.gl.get_attrib_location)(vs, c"aPos".as_ptr()) as GLuint;
        (r.gl.enable_vertex_attrib_array)(place);
        (r.gl.vertex_attrib_pointer)(place, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
        (r.gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
    }
    same(r.pixel(8, 8), GREEN)
}
