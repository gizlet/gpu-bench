//! The six tests, their reference values and how results become scores.
//!
//! A test's score is `1000 × value / reference`, and the composite is the
//! weighted geometric mean of the six scores, so one strong test cannot hide a
//! weak one. The reference values are provisional estimates for an R36S V30 on
//! Gizlet OS until they are calibrated on that handheld; ratios between two
//! devices do not depend on them, because every device divides by the same
//! numbers. Scores are always recomputed from the raw values, so a later
//! calibration rescales old results too.

/// Changes whenever a workload changes, which makes older results incomparable.
pub const BENCH_VERSION: u32 = 1;
/// Names the reference values in effect.
pub const REFERENCE: &str = "provisional-1";
/// Every scored test renders into an off-screen target of this size.
pub const OFFSCREEN: (i32, i32) = (640, 480);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TestId {
    Fill,
    Alu,
    Geom,
    Batch,
    Tex,
    Scene,
}

pub struct Spec {
    pub key: &'static str,
    pub unit: &'static str,
    pub weight: f64,
    pub reference: f64,
    pub zh: &'static str,
    pub en: &'static str,
    pub zh_about: &'static str,
    pub en_about: &'static str,
}

const SPECS: [Spec; 6] = [
    Spec {
        key: "fillrate",
        unit: "MPix/s",
        weight: 0.20,
        reference: 230.0,
        zh: "像素填充",
        en: "Fill rate",
        zh_about: "8 层全屏半透明贴图叠加：内存带宽与混合吞吐",
        en_about: "8 full-screen blended texture layers: memory bandwidth and blending",
    },
    Spec {
        key: "shader_alu",
        unit: "MPix/s",
        weight: 0.20,
        reference: 22.0,
        zh: "片元算力",
        en: "Shader ALU",
        zh_about: "程序化噪声与光照，几乎不采样纹理：着色器算力",
        en_about: "Procedural noise and lighting with almost no texture reads: shader math",
    },
    Spec {
        key: "geom_3d",
        unit: "MTris/s",
        weight: 0.20,
        reference: 2.4,
        zh: "3D 几何",
        en: "3D geometry",
        zh_about: "静态顶点缓冲 + 硬件实例化，每帧约 2.4 万三角形",
        en_about: "Static vertex buffers and hardware instancing, about 24k triangles a frame",
    },
    Spec {
        key: "batch_2d",
        unit: "K verts/s",
        weight: 0.15,
        reference: 260.0,
        zh: "2D 批提交",
        en: "2D batching",
        zh_about: "每帧 3584 个动态顶点、32 次裁剪切换：驱动与 CPU 开销",
        en_about: "3,584 dynamic vertices and 32 scissor changes a frame: driver and CPU cost",
    },
    Spec {
        key: "tex_bw",
        unit: "MTexels/s",
        weight: 0.10,
        reference: 140.0,
        zh: "纹理带宽",
        en: "Texture bandwidth",
        zh_about: "两张 1024² 多级纹理，每像素 4 次三线性采样",
        en_about: "Two mipmapped 1024² textures, 4 trilinear samples per pixel",
    },
    Spec {
        key: "combined_scene",
        unit: "FPS",
        weight: 0.15,
        reference: 60.0,
        zh: "综合场景",
        en: "Combined scene",
        zh_about: "3D 场景 + 粒子 + HUD；另测原生分辨率帧率",
        en_about: "3D scene with particles and a HUD, plus a run at the native resolution",
    },
];

impl TestId {
    pub const ALL: [TestId; 6] = [TestId::Fill, TestId::Alu, TestId::Geom, TestId::Batch, TestId::Tex, TestId::Scene];

    pub fn spec(self) -> &'static Spec {
        &SPECS[self as usize]
    }

    pub fn key(self) -> &'static str {
        self.spec().key
    }

    pub fn from_key(key: &str) -> Option<TestId> {
        TestId::ALL.into_iter().find(|id| id.key() == key)
    }
}

/// `1000 × value / reference`.
pub fn score(id: TestId, value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        1000.0 * value / id.spec().reference
    } else {
        0.0
    }
}

/// The weighted geometric mean of all six scores, or `None` unless every test
/// has a positive score.
pub fn composite(scores: &[(TestId, f64)]) -> Option<f64> {
    if TestId::ALL.iter().any(|id| !scores.iter().any(|(s, v)| s == id && *v > 0.0)) {
        return None;
    }
    let mut weight = 0.0;
    let mut sum = 0.0;
    for id in TestId::ALL {
        let value = scores.iter().find(|(s, _)| *s == id).map(|(_, v)| *v)?;
        weight += id.spec().weight;
        sum += id.spec().weight * value.ln();
    }
    Some((sum / weight).exp())
}

/// `+12%` style difference of `a` over `b`.
pub fn percent(a: f64, b: f64) -> String {
    if b <= 0.0 || !a.is_finite() || !b.is_finite() {
        return "—".into();
    }
    let p = (a / b - 1.0) * 100.0;
    if p.abs() < 0.5 {
        "±0%".into()
    } else if p > 0.0 {
        format!("+{p:.0}%")
    } else {
        format!("{p:.0}%")
    }
}

/// A raw value with enough digits to compare.
pub fn format_value(value: f64) -> String {
    if value >= 100.0 {
        format!("{value:.0}")
    } else if value >= 10.0 {
        format!("{value:.1}")
    } else {
        format!("{value:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one() {
        let sum: f64 = TestId::ALL.iter().map(|id| id.spec().weight).sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn reference_values_score_one_thousand() {
        let all: Vec<_> = TestId::ALL.iter().map(|&id| (id, score(id, id.spec().reference))).collect();
        for (_, s) in &all {
            assert!((s - 1000.0).abs() < 1e-9);
        }
        assert!((composite(&all).unwrap() - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn composite_ratio_does_not_depend_on_references() {
        // Device B is 20% faster than device A in every test.
        let a: Vec<_> = TestId::ALL.iter().map(|&id| (id, score(id, 10.0))).collect();
        let b: Vec<_> = TestId::ALL.iter().map(|&id| (id, score(id, 12.0))).collect();
        let ratio = composite(&b).unwrap() / composite(&a).unwrap();
        assert!((ratio - 1.2).abs() < 1e-9);
    }

    #[test]
    fn composite_needs_every_test() {
        let some: Vec<_> = TestId::ALL[..5].iter().map(|&id| (id, 900.0)).collect();
        assert!(composite(&some).is_none());
        let mut zero: Vec<_> = TestId::ALL.iter().map(|&id| (id, 900.0)).collect();
        zero[2].1 = 0.0;
        assert!(composite(&zero).is_none());
    }

    #[test]
    fn keys_round_trip() {
        for id in TestId::ALL {
            assert_eq!(TestId::from_key(id.key()), Some(id));
        }
        assert_eq!(percent(110.0, 100.0), "+10%");
        assert_eq!(percent(90.0, 100.0), "-10%");
        assert_eq!(percent(100.2, 100.0), "±0%");
    }
}
