//! Alternate two VBO/EBO pairs. Upload each store once at offset zero,
//! then draw from non-overlapping slices without overwriting earlier draws.
use super::*;
use crate::split_indexed::Meshes;

pub(super) struct GlesSplit {
    meshes: Meshes,
    programs: [GLuint; 2],
    buffers: [GLuint; 4],
}

fn program(ctx: &GlContext, wide: bool) -> Result<GLuint, String> {
    let mut names = vec!["aPos", "aUv", "aColor", "aFirst", "aSecond"];
    if wide {
        names.insert(1, "aNormal");
    }
    let locations: Vec<_> = names.into_iter().enumerate().map(|(i, name)| (i as GLuint, name)).collect();
    let normal = if wide { "ATTR vec3 aNormal;" } else { "" };
    let tint = if wide { "vTint = vTint * 0.75 + aNormal * 0.25;" } else { "" };
    let vs = format!(
        "{}\nATTR vec3 aPos;\n{normal}\nATTR vec2 aUv;\nATTR vec4 aColor;\nATTR vec4 aFirst;\nATTR vec4 aSecond;
VARY vec3 vTint;
void main() {{
    vTint = (vec3(aUv, aPos.z) + aColor.rgb + aFirst.rgb + aSecond.rgb) * 0.25;
    {tint}
    gl_Position = vec4(aPos.xy, 0.5, 1.0);
}}",
        sh::vs_header(ctx.dialect)
    );
    let fs = format!("{}\nVARY vec3 vTint;\nvoid main() {{ FRAG = vec4(vTint, 1.0); }}", sh::fs_header(ctx.dialect));
    ctx.gl.compile_program(&vs, &fs, &locations)
}

impl GlesSplit {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let narrow = program(ctx, false)?;
        let wide = program(ctx, true).inspect_err(|_| unsafe { (gl.delete_program)(narrow) })?;
        let meshes = Meshes::new(injected_fault().as_deref() == Some("stale_index"));
        let mut buffers = [0; 4];
        let pass = meshes.pass(0);
        unsafe {
            (gl.gen_buffers)(4, buffers.as_mut_ptr());
            for pair in buffers.as_chunks::<2>().0 {
                for (target, id, capacity) in [
                    (GL_ARRAY_BUFFER, pair[0], pass.vertices.len()),
                    (GL_ELEMENT_ARRAY_BUFFER, pair[1], pass.index_bytes()),
                ] {
                    (gl.bind_buffer)(target, id);
                    (gl.buffer_data)(target, capacity as GLsizeiptr, std::ptr::null(), GL_STREAM_DRAW);
                }
            }
        }
        Ok(Self { meshes, programs: [narrow, wide], buffers })
    }

    fn draw(&self, gl: &GlFns, seq: u64) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            for i in 0..5 {
                (gl.enable_vertex_attrib_array)(i);
            }
            let pass = self.meshes.pass(seq);
            let pair = 2 * (seq as usize % 2);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.buffers[pair + 1]);
            (gl.buffer_sub_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                0,
                pass.index_bytes() as GLsizeiptr,
                pass.indices.as_ptr().cast(),
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.buffers[pair]);
            (gl.buffer_sub_data)(GL_ARRAY_BUFFER, 0, pass.vertices.len() as GLsizeiptr, pass.vertices.as_ptr().cast());
            for d in &pass.draws {
                let stride = if d.wide { 36 } else { 28 };
                let uv = if d.wide { 2 } else { 1 };
                (gl.use_program)(self.programs[usize::from(d.wide)]);
                (gl.vertex_attrib_pointer)(
                    0,
                    3,
                    GL_FLOAT,
                    GL_FALSE,
                    stride,
                    (d.main + stride as usize - 12) as *const c_void,
                );
                if d.wide {
                    (gl.enable_vertex_attrib_array)(5);
                    (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, stride, (d.main + 12) as *const c_void);
                } else {
                    (gl.disable_vertex_attrib_array)(5);
                }
                (gl.vertex_attrib_pointer)(uv, 2, GL_FLOAT, GL_FALSE, stride, d.main as *const c_void);
                (gl.vertex_attrib_pointer)(uv + 1, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, (d.main + 8) as *const c_void);
                (gl.vertex_attrib_pointer)(uv + 2, 4, GL_UNSIGNED_BYTE, GL_TRUE, 8, d.aux as *const c_void);
                (gl.vertex_attrib_pointer)(uv + 3, 4, GL_UNSIGNED_BYTE, GL_TRUE, 8, (d.aux + 4) as *const c_void);
                (gl.draw_elements)(
                    GL_TRIANGLES,
                    d.count as GLsizei,
                    GL_UNSIGNED_SHORT,
                    (2 * d.first_index) as *const c_void,
                );
            }
            for i in 0..6 {
                (gl.disable_vertex_attrib_array)(i);
            }
        }
    }
}
impl GlesWorkload for GlesSplit {
    fn per_pass(&self) -> f64 {
        self.meshes.triangles as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, seq);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            for p in self.programs {
                (gl.delete_program)(p);
            }
            (gl.delete_buffers)(4, self.buffers.as_ptr());
        }
    }
}
