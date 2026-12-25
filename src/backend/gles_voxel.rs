//! G11.8 `voxel_compact_instanced` on GLES 3.0 / GL 3.3 Core (child module of `gles_work`).

use super::*;
use crate::voxel_compact as vc;

fn terrain_vs(dialect: GlDialect) -> String {
    let hdr = sh::vs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec3 aPos;
in vec2 aTile;
in vec4 aAttr;
flat out vec2 vTile;
flat out float vCutout;
out vec2 vLocalUv;
out float vLight;
void main() {{
    float nx = aPos.x / 320.0 - 1.0;
    float ny = aPos.y / 240.0 - 1.0;
    float nz = aPos.z / 1000.0;
    vTile = aTile;
    vCutout = aAttr.w;
    vLocalUv = aAttr.xy / 8.0;
    vLight = aAttr.z / 255.0;
    gl_Position = vec4(nx, ny, nz, 1.0);
}}
"
    )
}

fn terrain_fs(dialect: GlDialect) -> String {
    let hdr = sh::fs_es3_raw_header(dialect);
    format!(
        "{hdr}
flat in vec2 vTile;
flat in float vCutout;
in vec2 vLocalUv;
in float vLight;
uniform sampler2D uAtlas;
out vec4 fragOut;
void main() {{
    vec2 ti = clamp(floor(vLocalUv * 8.0), vec2(0.0), vec2(7.0));
    vec2 auv = (vTile * 8.0 + ti + 0.5) / 64.0;
    vec4 tc = texture(uAtlas, auv);
    if (vCutout > 0.5 && tc.a < 0.5) {{
        discard;
    }}
    float lit = 0.35 + 0.65 * vLight;
    fragOut = vec4(tc.rgb * lit, 1.0);
}}
"
    )
}

fn inst_vs(dialect: GlDialect) -> String {
    let hdr = sh::vs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec3 aPos;
uniform mat4 uModels[24];
uniform vec4 uColors[24];
flat out vec3 vColor;
void main() {{
    int iid = gl_InstanceID;
    vColor = uColors[iid].rgb;
    gl_Position = uModels[iid] * vec4(aPos, 1.0);
}}
"
    )
}

fn inst_fs(dialect: GlDialect) -> String {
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

fn comp_vs(dialect: GlDialect) -> String {
    let hdr = sh::vs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec2 aPos;
in vec2 aUv;
out vec2 vUv;
void main() {{
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}}
"
    )
}

fn comp_fs(dialect: GlDialect) -> String {
    let hdr = sh::fs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec2 vUv;
uniform sampler2D uScene;
out vec4 fragOut;
void main() {{
    vec2 p = floor(vUv * vec2(640.0, 480.0));
    fragOut = vec4(texture(uScene, (p + 0.5) / vec2(640.0, 480.0)).rgb, 1.0);
}}
"
    )
}

unsafe fn setup_terrain_attribs(gl: &GlFns, vbo: GLuint) {
    (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
    // Exact 12-byte unnormalized integer layout: SHORT×3 (0), UBYTE×2 (6), UBYTE×4 (8).
    (gl.enable_vertex_attrib_array)(0);
    (gl.vertex_attrib_pointer)(0, 3, GL_SHORT, GL_FALSE, 12, std::ptr::null());
    (gl.enable_vertex_attrib_array)(1);
    (gl.vertex_attrib_pointer)(1, 2, GL_UNSIGNED_BYTE, GL_FALSE, 12, 6 as *const c_void);
    (gl.enable_vertex_attrib_array)(2);
    (gl.vertex_attrib_pointer)(2, 4, GL_UNSIGNED_BYTE, GL_FALSE, 12, 8 as *const c_void);
}

pub(super) struct GlesVoxelCompact {
    terrain_prog: GLuint,
    inst_prog: GLuint,
    comp_prog: GLuint,
    hud_prog: GLuint,
    u_atlas: GLint,
    u_models: GLint,
    u_colors: GLint,
    u_scene: GLint,
    static_vbos: [GLuint; vc::STATIC_CHUNKS],
    static_vaos: [GLuint; vc::STATIC_CHUNKS],
    box_vbo: GLuint,
    box_vao: GLuint,
    hud_vbo: GLuint,
    hud_ebo: GLuint,
    quad_vbo: GLuint,
    quad_ebo: GLuint,
    atlas_tex: GLuint,
    off_fbo: GLuint,
    off_tex: GLuint,
    off_depth: GLuint,
    models_flat: Vec<f32>,
}

impl GlesVoxelCompact {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        if gl.draw_arrays_instanced.is_none() {
            return Err("voxel_compact_instanced requires glDrawArraysInstanced".into());
        }
        let (Some(gen_vao), Some(bind_vao), Some(del_vao)) =
            (gl.gen_vertex_arrays, gl.bind_vertex_array, gl.delete_vertex_arrays)
        else {
            return Err("voxel_compact_instanced requires VAOs".into());
        };
        let _ = drain_gl_errors(gl);

        let terrain_prog = gl.compile_program(
            &terrain_vs(ctx.dialect),
            &terrain_fs(ctx.dialect),
            &[(0, "aPos"), (1, "aTile"), (2, "aAttr")],
        )?;
        let inst_prog = gl
            .compile_program(&inst_vs(ctx.dialect), &inst_fs(ctx.dialect), &[(0, "aPos")])
            .inspect_err(|_| unsafe { (gl.delete_program)(terrain_prog) })?;
        let comp_prog = gl
            .compile_program(&comp_vs(ctx.dialect), &comp_fs(ctx.dialect), &[(0, "aPos"), (1, "aUv")])
            .inspect_err(|_| unsafe {
                (gl.delete_program)(terrain_prog);
                (gl.delete_program)(inst_prog);
            })?;
        let hud_vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let hud_fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let hud_prog = gl.compile_program(&hud_vs, &hud_fs, &[(0, "aPos"), (1, "aColor")]).inspect_err(|_| unsafe {
            (gl.delete_program)(terrain_prog);
            (gl.delete_program)(inst_prog);
            (gl.delete_program)(comp_prog);
        })?;

        let mut static_vbos = [0u32; vc::STATIC_CHUNKS];
        let mut static_vaos = [0u32; vc::STATIC_CHUNKS];
        let mut box_vbo = 0u32;
        let mut box_vao = 0u32;
        let mut hud_vbo = 0u32;
        let mut hud_ebo = 0u32;
        let mut off_fbo = 0u32;
        let mut off_tex = 0u32;
        let mut off_depth = 0u32;
        let atlas_tex =
            make_rgba_tex(gl, vc::ATLAS_SIZE, vc::ATLAS_SIZE, vc::atlas_rgba(), false, GL_NEAREST, GL_CLAMP_TO_EDGE);

        unsafe {
            (gl.gen_buffers)(vc::STATIC_CHUNKS as GLsizei, static_vbos.as_mut_ptr());
            gen_vao(vc::STATIC_CHUNKS as GLsizei, static_vaos.as_mut_ptr());
            for i in 0..vc::STATIC_CHUNKS {
                let verts = vc::chunk_verts_12(i, 0);
                bind_vao(static_vaos[i]);
                (gl.bind_buffer)(GL_ARRAY_BUFFER, static_vbos[i]);
                (gl.buffer_data)(
                    GL_ARRAY_BUFFER,
                    std::mem::size_of_val(verts.as_slice()) as GLsizeiptr,
                    verts.as_ptr().cast(),
                    GL_STATIC_DRAW,
                );
                setup_terrain_attribs(gl, static_vbos[i]);
            }

            // Instanced cube mesh VBO/VAO
            let cube = vc::cube_verts();
            (gl.gen_buffers)(1, &mut box_vbo);
            gen_vao(1, &mut box_vao);
            bind_vao(box_vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, box_vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(cube) as GLsizeiptr,
                cube.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 12, std::ptr::null());
            bind_vao(ctx.default_vao);

            // HUD overlay bar quads (2 bars = 8 verts, 12 indices)
            let mut hv = Vec::with_capacity(8 * 7);
            let mut hi = Vec::<u16>::with_capacity(12);
            for (bi, (rect, col)) in
                [(vc::HUD_TOP_RECT, vc::HUD_TOP_COLOR), (vc::HUD_BOT_RECT, vc::HUD_BOT_COLOR)].into_iter().enumerate()
            {
                let x0 = rect[0] as f32 / (W as f32 * 0.5) - 1.0;
                let y0 = rect[1] as f32 / (H as f32 * 0.5) - 1.0;
                let x1 = rect[2] as f32 / (W as f32 * 0.5) - 1.0;
                let y1 = rect[3] as f32 / (H as f32 * 0.5) - 1.0;
                let cf = col.map(|c| c as f32 / 255.0);
                for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                    hv.extend_from_slice(&[px, py, 0.0, cf[0], cf[1], cf[2], cf[3]]);
                }
                let b = (bi * 4) as u16;
                hi.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            }
            (gl.gen_buffers)(1, &mut hud_vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, hud_vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(hv.as_slice()) as GLsizeiptr,
                hv.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.gen_buffers)(1, &mut hud_ebo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, hud_ebo);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(hi.as_slice()) as GLsizeiptr,
                hi.as_ptr().cast(),
                GL_STATIC_DRAW,
            );

            // Offscreen RGBA8 + depth FBO
            (gl.gen_textures)(1, &mut off_tex);
            (gl.bind_texture)(GL_TEXTURE_2D, off_tex);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8 as GLint,
                W,
                H,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                std::ptr::null(),
            );
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);

            (gl.gen_renderbuffers)(1, &mut off_depth);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, off_depth);
            (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, W, H);

            (gl.gen_framebuffers)(1, &mut off_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, off_fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, off_tex, 0);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, off_depth);
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            let err = drain_gl_errors(gl);
            if st != GL_FRAMEBUFFER_COMPLETE || err.is_some() {
                del_vao(vc::STATIC_CHUNKS as GLsizei, static_vaos.as_ptr());
                del_vao(1, &box_vao);
                (gl.delete_buffers)(vc::STATIC_CHUNKS as GLsizei, static_vbos.as_ptr());
                (gl.delete_buffers)(3, [box_vbo, hud_vbo, hud_ebo].as_ptr());
                (gl.delete_framebuffers)(1, &off_fbo);
                (gl.delete_renderbuffers)(1, &off_depth);
                (gl.delete_textures)(2, [off_tex, atlas_tex].as_ptr());
                (gl.delete_program)(terrain_prog);
                (gl.delete_program)(inst_prog);
                (gl.delete_program)(comp_prog);
                (gl.delete_program)(hud_prog);
                return Err(format!("voxel_compact offscreen FBO incomplete (status 0x{st:x}, gl_err {err:?})"));
            }
        }
        let (quad_vbo, quad_ebo) = make_unit_quad(gl);
        let models_flat: Vec<f32> = vc::inst_models().iter().flat_map(|m| *m).collect();

        Ok(Self {
            u_atlas: gl.uloc(terrain_prog, c"uAtlas"),
            u_models: gl.uloc(inst_prog, c"uModels"),
            u_colors: gl.uloc(inst_prog, c"uColors"),
            u_scene: gl.uloc(comp_prog, c"uScene"),
            terrain_prog,
            inst_prog,
            comp_prog,
            hud_prog,
            static_vbos,
            static_vaos,
            box_vbo,
            box_vao,
            hud_vbo,
            hud_ebo,
            quad_vbo,
            quad_ebo,
            atlas_tex,
            off_fbo,
            off_tex,
            off_depth,
            models_flat,
        })
    }

    fn draw(&self, ctx: &GlContext, target_fbo: GLuint, dyn_shift: u8, phase: f32) {
        let gl = &ctx.gl;
        let (Some(gen_vao), Some(bind_vao), Some(del_vao), Some(draw_inst)) =
            (gl.gen_vertex_arrays, gl.bind_vertex_array, gl.delete_vertex_arrays, gl.draw_arrays_instanced)
        else {
            return;
        };
        let colors = vc::inst_colors(phase);
        unsafe {
            // Pass 1: offscreen RGBA8+Depth (terrain clusters + instanced boxes in SAME pass!)
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.off_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.disable)(GL_BLEND);
            (gl.disable)(GL_CULL_FACE);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_mask)(GL_TRUE);
            (gl.depth_func)(GL_LESS);
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            (gl.use_program)(self.terrain_prog);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.atlas_tex);
            (gl.uniform1i)(self.u_atlas, 0);

            for &vao in &self.static_vaos {
                bind_vao(vao);
                (gl.draw_arrays)(GL_TRIANGLES, 0, vc::VERTS_PER_CHUNK as GLsizei);
            }

            // 2 freshly created & deleted dynamic chunk VBOs/VAOs every frame
            let mut dyn_vbos = [0u32; 2];
            let mut dyn_vaos = [0u32; 2];
            (gl.gen_buffers)(2, dyn_vbos.as_mut_ptr());
            gen_vao(2, dyn_vaos.as_mut_ptr());
            for di in 0..2 {
                let verts = vc::chunk_verts_12(vc::STATIC_CHUNKS + di, dyn_shift);
                bind_vao(dyn_vaos[di]);
                (gl.bind_buffer)(GL_ARRAY_BUFFER, dyn_vbos[di]);
                (gl.buffer_data)(
                    GL_ARRAY_BUFFER,
                    std::mem::size_of_val(verts.as_slice()) as GLsizeiptr,
                    verts.as_ptr().cast(),
                    GL_STREAM_DRAW,
                );
                setup_terrain_attribs(gl, dyn_vbos[di]);
                (gl.draw_arrays)(GL_TRIANGLES, 0, vc::VERTS_PER_CHUNK as GLsizei);
            }
            bind_vao(self.box_vao);
            (gl.use_program)(self.inst_prog);
            (gl.uniform_matrix4fv)(self.u_models, vc::INST_COUNT as GLsizei, GL_FALSE, self.models_flat.as_ptr());
            (gl.uniform4fv)(self.u_colors, vc::INST_COUNT as GLsizei, colors.as_ptr().cast());
            draw_inst(GL_TRIANGLES, 0, vc::CUBE_VERTS as GLsizei, vc::INST_COUNT as GLsizei);

            bind_vao(ctx.default_vao);
            del_vao(2, dyn_vaos.as_ptr());
            (gl.delete_buffers)(2, dyn_vbos.as_ptr());

            // Pass 2: composite offscreen 3D FBO -> target ring FBO + blended HUD bars
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_BLEND);
            (gl.use_program)(self.comp_prog);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.off_tex);
            (gl.uniform1i)(self.u_scene, 0);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);

            (gl.enable)(GL_BLEND);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
            (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            (gl.use_program)(self.hud_prog);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.hud_vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.hud_ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.draw_elements)(GL_TRIANGLES, 12, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
            (gl.disable)(GL_BLEND);
        }
    }
}

impl GlesWorkload for GlesVoxelCompact {
    fn per_pass(&self) -> f64 {
        vc::mtris_per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(ctx, target_fbo, (seq % 16) as u8, (seq % 16) as f32 * 0.01);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(ctx, target_fbo, 0, 0.0);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            if let Some(del_vao) = gl.delete_vertex_arrays {
                del_vao(vc::STATIC_CHUNKS as GLsizei, self.static_vaos.as_ptr());
                del_vao(1, &self.box_vao);
            }
            (gl.delete_buffers)(vc::STATIC_CHUNKS as GLsizei, self.static_vbos.as_ptr());
            (gl.delete_buffers)(5, [self.box_vbo, self.hud_vbo, self.hud_ebo, self.quad_vbo, self.quad_ebo].as_ptr());
            (gl.delete_textures)(2, [self.atlas_tex, self.off_tex].as_ptr());
            (gl.delete_renderbuffers)(1, &self.off_depth);
            (gl.delete_framebuffers)(1, &self.off_fbo);
            (gl.delete_program)(self.terrain_prog);
            (gl.delete_program)(self.inst_prog);
            (gl.delete_program)(self.comp_prog);
            (gl.delete_program)(self.hud_prog);
        }
    }
}
