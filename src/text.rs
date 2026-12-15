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

/// Every Chinese string the interface draws, so rayui can rasterize the glyphs
/// before the first frame.
pub const SEED: &str = "显卡跑分全部运行单项测试三分钟压热稳定性成绩对比历史返回取消确定开始结果已保存到本机设备型号系统处理器图形驱动上限屏幕分辨率原生帧率平均低帧验证通过未失败暂定基准分换算请选择左右切换语言像素填充片元算力几何批提交纹理带宽综合场景每秒万三角形顶点次采样层叠加程序化噪声光照静态缓冲硬件实例动态裁剪多级粒子另测温度降频保留最高最低正在预热校准测量离屏渲染中空格没有记录先跑一次再来不同版本软件差异含渲染器的分数与上一次第秒共项约内存兆赫摄氏度℃×·—：（）%";
