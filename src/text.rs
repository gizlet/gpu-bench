//! Simplified Chinese and English.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Zh,
    En,
}

impl Lang {
    /// `GIZLET_LANG` (`zh-CN`, `en`, …); Chinese unless it asks for English.
    pub fn detect() -> Lang {
        match std::env::var("GIZLET_LANG") {
            Ok(v) if v.to_lowercase().starts_with("en") => Lang::En,
            Ok(v) if v.to_lowercase().starts_with("zh") => Lang::Zh,
            Ok(_) => Lang::En,
            Err(_) => {
                if cfg!(target_os = "emscripten") {
                    Lang::En
                } else {
                    Lang::Zh
                }
            }
        }
    }

    pub fn toggle(self) -> Lang {
        match self {
            Lang::Zh => Lang::En,
            Lang::En => Lang::Zh,
        }
    }

    pub fn pick<'a>(self, zh: &'a str, en: &'a str) -> &'a str {
        match self {
            Lang::Zh => zh,
            Lang::En => en,
        }
    }
}

/// Every Chinese character and symbol the interface draws, so rayui can
/// rasterize all glyphs before the first frame.
pub const SEED: &str = "§°±²·×Δ–—…‹›℃←↑→↓∈≤、。「」一万三上下不与两个中为主举义乎乒乓乘交享亮仅他代令件任份传位低体何作使例依保信值储像允元充兆先光入全共关其内再写冲准减凑几出函分切列则创初到制刷前剔剪副力加动化区半单卡即历压原参叉及双发取变叠口另只可台史右号合同名后吐向吞否含启告器噪四回因图在场均块型基填境声处备复多大失头夹套始子存学安完宏定实宽寄对导射少尔尾局层屏展属崩嵌工左差已布带帧常幕平并序库度延建开异式引张强归当录形彩影征待循心志态性恢息情成或才执扩批找把护报择拷持指按挡换据探接控掩提插摄摘操擎支收放效散数整文断斯方无日时明映显景暂曲最有未末本术机权束来板构析枚果染查栅标校样核格梯检模次止正此每比氏求沙没法泛注活流测浏浮涅消深混温渲溃源溢滚满滤点热照片版物特独率环理瓶生用界留的皮监盒盖目相看真着知矩短码硬确示禁离秒称移程稳空立符第等筛算管粒精糊系素索紧约级纹线组终绑结绕绘统绩续综缓编缘缝缩缺网置联背能自至色菲蒙藏行表裁装要覆规视览角解言计认记许设访证诊译试详语误请读调象贝负败贴赖赫走超越足跑跨路跳轮软载较辑辨边过运近返还这进迟迭退适选透逐递逗通速逻逼道遮部采释里重量钟链销错闭问队防阴阵附降限除隐隔障集零雾需静非面页顶项预颈频颜驱验骨骼高默齐（），：；和替疏稀连长习惯考扇命见各条由总是包阶段更新给画案间询栏步途种改清排百橙旧好菜你就会功起径～删掉拟播截档略往很小它决从首顿倍材繁状都直老游戏植品框抓折刚暗打做偏推送描述骤十字地务反馈供判";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::GraphicsApi;
    use crate::score::{BenchTest, FullGroup, FullTestId, TestId};

    #[test]
    fn seed_covers_every_glyph_of_the_interface() {
        let mut missing = Vec::new();
        let mut check = |s: &str| {
            for ch in s.chars() {
                if ch as u32 > 127 && !SEED.contains(ch) && !missing.contains(&ch) {
                    missing.push(ch);
                }
            }
        };
        for source in [
            include_str!("ui.rs"),
            include_str!("features.rs"),
            include_str!("api.rs"),
            include_str!("worker.rs"),
            include_str!("backend/mod.rs"),
            include_str!("backend/gles_ffi.rs"),
            include_str!("backend/vulkan_ffi.rs"),
        ] {
            check(source);
        }
        for id in TestId::ALL {
            check(id.spec().zh);
            check(id.spec().zh_about);
        }
        for g in FullGroup::ALL {
            check(g.spec().zh);
        }
        for id in FullTestId::ALL {
            check(id.spec().zh);
            check(id.spec().zh_about);
            check(id.spec().es2_note_zh);
            for api in GraphicsApi::ALL {
                check(BenchTest::Full(id).na_note(api).0);
            }
        }
        assert!(missing.is_empty(), "Missing SEED glyphs: {missing:?}");
    }
}
