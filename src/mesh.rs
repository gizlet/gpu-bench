//! Static vertex buffers drawn with a program's own attributes.
//!
//! Uses a vertex array object where the driver has one (always on OpenGL 3.3
//! and ES 3.0, usually on WebGL 1) and otherwise binds the attributes for each
//! draw and unbinds them afterwards, so raylib's own batches never read them.

use raylib_sys as ffi;

pub struct Attr<'a> {
    pub loc: i32,
    pub data: &'a [f32],
    pub comps: i32,
    /// 0 per vertex, 1 per instance.
    pub divisor: i32,
}

struct Bound {
    loc: u32,
    vbo: u32,
    comps: i32,
    divisor: i32,
}

pub struct Mesh {
    vao: u32,
    attrs: Vec<Bound>,
    ebo: u32,
    pub count: i32,
}

impl Mesh {
    pub fn new(attrs: &[Attr], indices: &[u16]) -> Mesh {
        unsafe {
            let vao = ffi::rlLoadVertexArray();
            if vao != 0 {
                ffi::rlEnableVertexArray(vao);
            }
            let mut bound = Vec::new();
            for a in attrs.iter().filter(|a| a.loc >= 0 && !a.data.is_empty()) {
                let vbo = ffi::rlLoadVertexBuffer(a.data.as_ptr().cast(), std::mem::size_of_val(a.data) as i32, false);
                let b = Bound { loc: a.loc as u32, vbo, comps: a.comps, divisor: a.divisor };
                if vao != 0 {
                    point(&b);
                }
                bound.push(b);
            }
            let ebo =
                ffi::rlLoadVertexBufferElement(indices.as_ptr().cast(), std::mem::size_of_val(indices) as i32, false);
            if vao != 0 {
                ffi::rlDisableVertexArray();
            }
            ffi::rlDisableVertexBuffer();
            ffi::rlDisableVertexBufferElement();
            Mesh { vao, attrs: bound, ebo, count: indices.len() as i32 }
        }
    }

    /// Draws the mesh `instances` times with the bound program.
    pub fn draw(&self, instances: i32) {
        unsafe {
            if self.vao != 0 {
                ffi::rlEnableVertexArray(self.vao);
            } else {
                for b in &self.attrs {
                    point(b);
                }
                ffi::rlEnableVertexBufferElement(self.ebo);
            }
            if instances > 1 || self.attrs.iter().any(|b| b.divisor > 0) {
                ffi::rlDrawVertexArrayElementsInstanced(0, self.count, std::ptr::null(), instances.max(1));
            } else {
                ffi::rlDrawVertexArrayElements(0, self.count, std::ptr::null());
            }
            if self.vao != 0 {
                ffi::rlDisableVertexArray();
            } else {
                for b in &self.attrs {
                    if b.divisor != 0 {
                        ffi::rlSetVertexAttributeDivisor(b.loc, 0);
                    }
                    ffi::rlDisableVertexAttribute(b.loc);
                }
                ffi::rlDisableVertexBuffer();
                ffi::rlDisableVertexBufferElement();
            }
        }
    }
}

unsafe fn point(b: &Bound) {
    ffi::rlEnableVertexBuffer(b.vbo);
    ffi::rlSetVertexAttribute(b.loc, b.comps, ffi::RL_FLOAT as i32, false, 0, 0);
    ffi::rlEnableVertexAttribute(b.loc);
    if b.divisor != 0 {
        ffi::rlSetVertexAttributeDivisor(b.loc, b.divisor);
    }
}

impl Drop for Mesh {
    fn drop(&mut self) {
        unsafe {
            for b in &self.attrs {
                ffi::rlUnloadVertexBuffer(b.vbo);
            }
            ffi::rlUnloadVertexBuffer(self.ebo);
            if self.vao != 0 {
                ffi::rlUnloadVertexArray(self.vao);
            }
        }
    }
}

/// A full-screen quad in clip space with texture coordinates.
pub fn quad(pos: i32, uv: i32) -> Mesh {
    let p = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let t = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    Mesh::new(
        &[Attr { loc: pos, data: &p, comps: 2, divisor: 0 }, Attr { loc: uv, data: &t, comps: 2, divisor: 0 }],
        &[0, 1, 2, 0, 2, 3],
    )
}

/// A lumpy rock: a UV sphere with deterministic bumps, as positions,
/// normals and indices. `segments × rings × 2` triangles, minus the poles.
pub fn rock(segments: u32, rings: u32, seed: u32) -> (Vec<f32>, Vec<f32>, Vec<u16>) {
    let bump = |i: u32, j: u32| {
        let h = crate::work::hash(seed.wrapping_mul(7919) ^ (i.wrapping_mul(73856093)) ^ (j.wrapping_mul(19349663)));
        0.82 + 0.3 * h
    };
    let mut pos = Vec::new();
    for j in 0..=rings {
        let v = j as f32 / rings as f32;
        let theta = v * std::f32::consts::PI;
        for i in 0..=segments {
            let u = i as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            // Seams and poles share one radius so the surface stays closed.
            let r = if j == 0 || j == rings { 1.0 } else { bump(i % segments, j) };
            pos.extend_from_slice(&[r * theta.sin() * phi.cos(), r * theta.cos(), r * theta.sin() * phi.sin()]);
        }
    }
    let row = segments + 1;
    let mut idx: Vec<u16> = Vec::new();
    for j in 0..rings {
        for i in 0..segments {
            let a = (j * row + i) as u16;
            let b = (j * row + i + 1) as u16;
            let c = ((j + 1) * row + i) as u16;
            let d = ((j + 1) * row + i + 1) as u16;
            if j != 0 {
                idx.extend_from_slice(&[a, b, c]);
            }
            if j != rings - 1 {
                idx.extend_from_slice(&[b, d, c]);
            }
        }
    }
    let mut nrm = vec![0.0f32; pos.len()];
    for t in idx.chunks(3) {
        let p = |k: u16| {
            let k = k as usize * 3;
            [pos[k], pos[k + 1], pos[k + 2]]
        };
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        for &k in t {
            let k = k as usize * 3;
            for axis in 0..3 {
                nrm[k + axis] += n[axis];
            }
        }
    }
    for n in nrm.chunks_mut(3) {
        // The triangles above wind counter-clockwise seen from outside, so the
        // summed face normals already point outward.
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
        n.iter_mut().for_each(|v| *v /= len);
    }
    (pos, nrm, idx)
}

#[cfg(test)]
mod tests {
    #[test]
    fn rock_is_closed_and_sized() {
        let (pos, nrm, idx) = super::rock(12, 10, 3);
        assert_eq!(pos.len(), nrm.len());
        assert_eq!(idx.len() % 3, 0);
        let tris = idx.len() / 3;
        assert_eq!(tris, 12 * 10 * 2 - 2 * 12);
        assert!(idx.iter().all(|&i| (i as usize) < pos.len() / 3));
        // Normals of the vertices the triangles use point away from the center.
        for k in idx.iter().map(|&i| i as usize * 3) {
            let dot = pos[k] * nrm[k] + pos[k + 1] * nrm[k + 1] + pos[k + 2] * nrm[k + 2];
            assert!(dot > 0.0, "normal {k} points inward");
        }
    }
}
