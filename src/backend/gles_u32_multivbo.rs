//! G9.3 `u32_index_multivbo_fmt` on GLES 3.0 / GL 3.3 Core (child module of `gles_work`).

use super::*;
use crate::u32_multivbo as um;

fn vs_src(dialect: GlDialect) -> String {
    let hdr = sh::vs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec4 aPosScale;
in vec4 aNrmTan;
in vec2 aUv;
in vec4 aInstColor;
uniform float uPhase;
flat out vec3 vColor;
void main() {{
    int iid = gl_InstanceID;
    float sx = float(iid % 8) * 80.0 + 8.0 + aPosScale.x * aPosScale.w;
    float sy = float(iid / 8) * 60.0 + 6.0 + aPosScale.y * aPosScale.w;
    vec3 nrm = clamp(aNrmTan.xyz * 0.5 + 0.5, 0.0, 1.0);
    float tanM = clamp(aNrmTan.w * 0.5 + 0.5, 0.0, 1.0);
    vec3 base = vec3(
        0.45 * aInstColor.r + 0.35 * aUv.x + 0.20 * nrm.x + uPhase,
        0.45 * aInstColor.g + 0.35 * aUv.y + 0.20 * nrm.y - 0.5 * uPhase,
        0.45 * aInstColor.b + 0.25 * tanM + 0.15 * nrm.z + 0.15 * aInstColor.a + 0.25 * uPhase
    );
    vColor = clamp(base, 0.0, 1.0);
    gl_Position = vec4(sx / 320.0 - 1.0, sy / 240.0 - 1.0, aPosScale.z, 1.0);
}}
"
    )
}

fn fs_src(dialect: GlDialect) -> String {
    let hdr = sh::fs_es3_raw_header(dialect);
    format!(
        "{hdr}
flat in vec3 vColor;
out vec4 fragOut;
void main() {{
    fragOut = vec4(vColor, 1.0);
}}
"
    )
}

pub(super) struct GlesU32MultiVbo {
    prog: GLuint,
    vbos: [GLuint; 4],
    ebo: GLuint,
    u_phase: GLint,
}

impl GlesU32MultiVbo {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        if gl.draw_elements_instanced.is_none() || gl.vertex_attrib_divisor.is_none() {
            return Err("u32_index_multivbo_fmt requires instanced drawing and vertexAttribDivisor".into());
        }
        let prog = gl.compile_program(
            &vs_src(ctx.dialect),
            &fs_src(ctx.dialect),
            &[(0, "aPosScale"), (1, "aNrmTan"), (2, "aUv"), (3, "aInstColor")],
        )?;
        let m = um::mesh();
        let mut vbos = [0u32; 4];
        let mut ebo = 0u32;
        unsafe {
            (gl.gen_buffers)(4, vbos.as_mut_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbos[0]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(m.pos_scale_f16.as_slice()) as GLsizeiptr,
                m.pos_scale_f16.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbos[1]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(m.nrm_tan_i16.as_slice()) as GLsizeiptr,
                m.nrm_tan_i16.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbos[2]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(m.uv_u16.as_slice()) as GLsizeiptr,
                m.uv_u16.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbos[3]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                m.inst_col_u8.len() as GLsizeiptr,
                m.inst_col_u8.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.gen_buffers)(1, &mut ebo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(m.indices_u32.as_slice()) as GLsizeiptr,
                m.indices_u32.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self { u_phase: gl.uloc(prog, c"uPhase"), prog, vbos, ebo })
    }

    fn draw(&self, gl: &GlFns, phase: f32) {
        let (Some(draw_inst), Some(div)) = (gl.draw_elements_instanced, gl.vertex_attrib_divisor) else {
            return;
        };
        unsafe {
            (gl.disable)(GL_BLEND);
            (gl.disable)(GL_CULL_FACE);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_mask)(GL_TRUE);
            (gl.depth_func)(GL_LESS);
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (gl.use_program)(self.prog);
            (gl.uniform1f)(self.u_phase, phase);

            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbos[0]);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 4, GL_HALF_FLOAT, GL_FALSE, 8, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbos[1]);
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_SHORT, GL_TRUE, 8, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbos[2]);
            (gl.enable_vertex_attrib_array)(2);
            (gl.vertex_attrib_pointer)(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, 4, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbos[3]);
            (gl.enable_vertex_attrib_array)(3);
            (gl.vertex_attrib_pointer)(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, 4, std::ptr::null());
            div(3, 1);

            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            draw_inst(
                GL_TRIANGLES,
                um::INDEX_COUNT as GLsizei,
                GL_UNSIGNED_INT,
                std::ptr::null(),
                um::INST_COUNT as GLsizei,
            );
            div(3, 0);
            for loc in 0..4 {
                (gl.disable_vertex_attrib_array)(loc);
            }
            (gl.disable)(GL_DEPTH_TEST);
        }
    }
}

impl GlesWorkload for GlesU32MultiVbo {
    fn per_pass(&self) -> f64 {
        um::mtris_per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 16) as f32 * 0.015);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(4, self.vbos.as_ptr());
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}
