//! Basic (6) and Full (16 groups, 64 tests) test definitions, per-API
//! applicability matrices, reference values and weighted geometric scoring.

use crate::api::{GraphicsApi, Suite, TestMode};

/// Changes whenever any workload's geometry, pass count or anti-cheat chain changes.
/// `BenchTest::since` names the tests that changed, so the others stay comparable.
pub const BENCH_VERSION: u32 = 15;
/// Names the reference values in effect (calibrated/targeted at R36S V30 Mali-G31).
pub const REFERENCE: &str = "r36s-v30-v4.8";
/// G14 to G16 take a fifth of the Full composite. The older groups keep their balance to each other.
const PRIOR_SCALE: f64 = 0.8 * 0.792;
/// Every scored test renders into a 4-FBO ring of this off-screen size.
pub const OFFSCREEN: (i32, i32) = (640, 480);

/// Basic suite: the six core throughput tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TestId {
    Fill,
    Alu,
    Geom,
    Batch,
    Tex,
    Scene,
}

/// Full suite: the sixteen instruction, extension, frame-graph, hardware-feature, command & everyday-path groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FullGroup {
    G1Fp32Math,
    G2BranchLoop,
    G3FuncTernary,
    G4IntBitwise,
    G5UboSkinning,
    G6TexFormats,
    G7RopDeriv,
    G8FboMrt,
    G9GeomInstancing,
    G10ExtAccel,
    G11EngineFramegraph,
    G12HwFeatures,
    G13ApiCommands,
    G14Loading,
    G15DrawPaths,
    G16Compute,
}

pub struct GroupSpec {
    pub id: &'static str,
    pub code: &'static str,
    pub weight: f64,
    pub zh: &'static str,
    pub en: &'static str,
}

const GROUP_SPECS: [GroupSpec; 16] = [
    GroupSpec {
        id: "G1_fp32_math",
        code: "G1",
        weight: 0.09 * PRIOR_SCALE,
        zh: "FP32 数学与超越函数",
        en: "FP32 Math",
    },
    GroupSpec {
        id: "G2_branch_loop",
        code: "G2",
        weight: 0.09 * PRIOR_SCALE,
        zh: "动态分支与循环",
        en: "Branch & Loop",
    },
    GroupSpec {
        id: "G3_func_ternary",
        code: "G3",
        weight: 0.07 * PRIOR_SCALE,
        zh: "函数、三目与预处理",
        en: "Funcs, Ternary & PP",
    },
    GroupSpec {
        id: "G4_int_bitwise",
        code: "G4",
        weight: 0.08 * PRIOR_SCALE,
        zh: "整数与位运算 ALU",
        en: "Int & Bitwise",
    },
    GroupSpec {
        id: "G5_ubo_skinning",
        code: "G5",
        weight: 0.09 * PRIOR_SCALE,
        zh: "大 Uniform/UBO 与蒙皮",
        en: "UBO & Skinning",
    },
    GroupSpec {
        id: "G6_tex_formats",
        code: "G6",
        weight: 0.11 * PRIOR_SCALE,
        zh: "多采样器、格式与 Mipmap",
        en: "Textures & Mips",
    },
    GroupSpec {
        id: "G7_rop_deriv",
        code: "G7",
        weight: 0.10 * PRIOR_SCALE,
        zh: "混合、模板、裁剪与导数",
        en: "ROP & Derivatives",
    },
    GroupSpec {
        id: "G8_fbo_mrt",
        code: "G8",
        weight: 0.09 * PRIOR_SCALE,
        zh: "多 Pass FBO、MRT 与 Keep-Load",
        en: "FBO/MRT/KeepLoad",
    },
    GroupSpec {
        id: "G9_geom_instancing",
        code: "G9",
        weight: 0.06 * PRIOR_SCALE,
        zh: "实例化与索引几何管线",
        en: "Instancing & Geom",
    },
    GroupSpec {
        id: "G10_ext_accel",
        code: "G10",
        weight: 0.11 * PRIOR_SCALE,
        zh: "扩展加速与真实回退",
        en: "Extensions & Fallbacks",
    },
    GroupSpec {
        id: "G11_engine_framegraph",
        code: "G11",
        weight: 0.11 * PRIOR_SCALE,
        zh: "真实引擎帧图与流式管线",
        en: "Frame-Graph & Streaming",
    },
    GroupSpec {
        id: "G12_hw_features",
        code: "G12",
        weight: 0.8 * 0.108,
        zh: "寄存器压力、MSAA、压缩/3D 纹理与计算",
        en: "RegPressure, MSAA, Tex & Compute",
    },
    GroupSpec {
        id: "G13_api_commands",
        code: "G13",
        weight: 0.8 * 0.10,
        zh: "全部 API 命令与少见用法",
        en: "API Commands & Rare Paths",
    },
    GroupSpec {
        id: "G14_loading_sync", code: "G14", weight: 0.08, zh: "加载、回读与等待", en: "Loading & Sync"
    },
    GroupSpec { id: "G15_draw_paths", code: "G15", weight: 0.08, zh: "日常绘制路径", en: "Everyday Draw Paths" },
    GroupSpec {
        id: "G16_compute_feedback", code: "G16", weight: 0.04, zh: "计算与粒子", en: "Compute & Feedback"
    },
];

impl FullGroup {
    pub const ALL: [FullGroup; 16] = [
        FullGroup::G1Fp32Math,
        FullGroup::G2BranchLoop,
        FullGroup::G3FuncTernary,
        FullGroup::G4IntBitwise,
        FullGroup::G5UboSkinning,
        FullGroup::G6TexFormats,
        FullGroup::G7RopDeriv,
        FullGroup::G8FboMrt,
        FullGroup::G9GeomInstancing,
        FullGroup::G10ExtAccel,
        FullGroup::G11EngineFramegraph,
        FullGroup::G12HwFeatures,
        FullGroup::G13ApiCommands,
        FullGroup::G14Loading,
        FullGroup::G15DrawPaths,
        FullGroup::G16Compute,
    ];

    pub fn spec(self) -> &'static GroupSpec {
        &GROUP_SPECS[self as usize]
    }
}

/// Full suite: all 64 deterministic coverage + throughput tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FullTestId {
    AluFp32Trans,
    AluFp32Special,
    CfBranchDiv,
    CfLoopDynamic,
    CfFuncInout,
    CfTernarySelect,
    CfPreprocessor,
    AluIntArith,
    AluBitwisePack,
    MemUboStd140,
    MemSkinningBones,
    TexMultiSampler,
    TexFormatsSwizzle,
    TexMipmapLod,
    CompactTexFboMip,
    RopBlendModes,
    RopStencilScissor,
    RopDiscardDeriv,
    FboMrtBlit,
    FboKeepLoad,
    GeomInstancingId,
    GeomIndexedRestart,
    U32IndexMultivboFmt,
    ExtFbfetchBlend,
    ExtCopySubrect,
    RopBlendExtended,
    FboMultipassChain,
    StreamDynamicDraw,
    ShaderUbershader,
    FboFeedbackAtlas,
    StreamSplitIndexed,
    Packed16FboEs2,
    MultisamplerDynamicRop,
    VoxelCompactInstanced,
    ShaderRegPressure,
    FboMsaaResolve,
    TexCompressed,
    Tex3dArrayCube,
    ComputeSsbo,
    ApiCommands,
    ApiExtensions,
    ProgramPipeline,
    TexLayerUpdate,
    FboMsTexture,
    DrawIndirect,
    QueryFence,
    TexelBuffer,
    TexLoadFormats,
    TexLoadMipmaps,
    TexStreamFrame,
    FboReadback,
    GpuRoundtrip,
    ShaderCompile,
    TexMinify,
    StateChurn,
    ClientArrays,
    GeomPointsLines,
    FboCopyGrab,
    FboShadowMap,
    FboHdrBlend,
    UboStream,
    ComputeImage,
    ComputeDispatches,
    TransformFeedback,
}

/// Any benchmark test across Basic (6) and Full (64).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BenchTest {
    Basic(TestId),
    Full(FullTestId),
}

#[allow(dead_code)]
pub struct Spec {
    pub key: &'static str,
    pub unit: &'static str,
    pub weight: f64,
    pub reference: f64,
    pub tolerance: u8,
    pub zh: &'static str,
    pub en: &'static str,
    pub zh_about: &'static str,
    pub en_about: &'static str,
}

#[allow(dead_code)]
pub struct FullSpec {
    pub key: &'static str,
    pub group: FullGroup,
    pub unit: &'static str,
    pub reference: f64,
    pub tolerance: u8,
    pub es2_tolerance: u8,
    pub es2: TestMode,
    pub es3: TestMode,
    pub vk: TestMode,
    pub es2_note_zh: &'static str,
    pub es2_note_en: &'static str,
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
        tolerance: 8,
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
        tolerance: 16,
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
        tolerance: 14,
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
        tolerance: 3,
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
        tolerance: 6,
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
        tolerance: 3,
        zh: "综合场景",
        en: "Combined scene",
        zh_about: "3D 场景 + 粒子 + HUD；另测原生分辨率帧率",
        en_about: "3D scene with particles and a HUD, plus a run at the native resolution",
    },
];

const FULL_SPECS: [FullSpec; 64] = [
    FullSpec {
        key: "alu_fp32_trans",
        group: FullGroup::G1Fp32Math,
        unit: "MPix/s",
        reference: 34.0,
        tolerance: 4,
        es2_tolerance: 6,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "FP32 超越函数链",
        en: "FP32 Transcendentals",
        zh_about: "sin/cos/atan/exp2/log2/pow/inversesqrt/sqrt + mod/fract/smoothstep/mix 复合链",
        en_about: "sin/cos/atan/exp2/log2/pow/inversesqrt/sqrt + mod/fract/smoothstep/mix chain",
    },
    FullSpec {
        key: "alu_fp32_special",
        group: FullGroup::G1Fp32Math,
        unit: "MPix/s",
        reference: 42.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "FP32 精度与矩阵运算",
        en: "FP32 Precision & Mat",
        zh_about: "FMA 乘加链、step/sign/abs、近零归一化保护、mat3*vec3 与 mat4*vec4 变换",
        en_about: "FMA chains, step/sign/abs, near-zero safe normalize, mat3*vec3 and mat4*vec4",
    },
    FullSpec {
        key: "cf_branch_div",
        group: FullGroup::G2BranchLoop,
        unit: "MPix/s",
        reference: 30.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "Warp 内发散分支",
        en: "Divergent Branching",
        zh_about: "4 层嵌套 if/else if/else，在 2×2 像素块内强制分叉，验证执行掩码恢复",
        en_about: "4-level nested if/else forcing 2x2 quad divergence and exec-mask reconvergence",
    },
    FullSpec {
        key: "cf_loop_dynamic",
        group: FullGroup::G2BranchLoop,
        unit: "MPix/s",
        reference: 22.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "静态上限≤32+动态break",
        es2_note_en: "static cap <=32 + break",
        zh: "动态边界循环与跳出",
        en: "Dynamic Loop/Break",
        zh_about: "Uniform 控制边界的 for/while，含数据相关 break/continue 迭代计数着色",
        en_about: "Uniform-bounded loops with data-dependent break/continue iteration shading",
    },
    FullSpec {
        key: "cf_func_inout",
        group: FullGroup::G3FuncTernary,
        unit: "MPix/s",
        reference: 36.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "嵌套函数与 inout/结构体",
        en: "Functions & inout",
        zh_about: "4 层自定义函数调用，in/out/inout 参数、结构体返回值、函数重载与局部数组写入",
        en_about: "4-deep function calls, in/out/inout params, struct returns, overloads, local arrays",
    },
    FullSpec {
        key: "cf_ternary_select",
        group: FullGroup::G3FuncTernary,
        unit: "MPix/s",
        reference: 45.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "嵌套三目与布尔选择",
        en: "Ternary & Bool Select",
        zh_about: "多层 ?: 选择链、lessThan/any/all 向量比较、&&/|| 短路副作用隔离",
        en_about: "Nested ?: chains, lessThan/any/all vector compares, &&/|| short-circuit isolation",
    },
    FullSpec {
        key: "cf_preprocessor",
        group: FullGroup::G3FuncTernary,
        unit: "MPix/s",
        reference: 45.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Na,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "GLSL 预处理与宏展开",
        en: "GLSL Preprocessor",
        zh_about: "空宏/对象宏/函数宏、嵌套与逗号参数、F (x) 区分、#if/#elif/#ifdef/#undef、\\ 续行与未知 #extension",
        en_about:
            "Empty/object/fn macros, nested/comma args, F (x) vs F(x), #if/#elif/#ifdef/#undef, \\ splice & #extension",
    },
    FullSpec {
        key: "alu_int_arith",
        group: FullGroup::G4IntBitwise,
        unit: "MPix/s",
        reference: 48.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "32 位整数算术与 Flat 传递",
        en: "32-bit Int ALU",
        zh_about: "int/uint 加减乘除取模、有符号负数运算及 VS→FS flat 整数插值传递",
        en_about: "32-bit int/uint add/sub/mul/div/mod, signed negatives, VS->FS flat integer varyings",
    },
    FullSpec {
        key: "alu_bitwise_pack",
        group: FullGroup::G4IntBitwise,
        unit: "MPix/s",
        reference: 60.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "位运算与位重解释",
        en: "Bitwise & Bitcast",
        zh_about: "& | ^ ~、算术/逻辑移位 << >>、floatBitsToUint/uintBitsToFloat、pack/unpack",
        en_about: "& | ^ ~, arithmetic/logical shifts << >>, floatBitsToUint/uintBitsToFloat, packing",
    },
    FullSpec {
        key: "mem_ubo_std140",
        group: FullGroup::G5UboSkinning,
        unit: "MPix/s",
        reference: 76.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "降级为 vec4[64] uniform 数组",
        es2_note_en: "vec4[64] uniform array",
        zh: "4 KiB std140 UBO 动态索引",
        en: "std140 UBO Indexing",
        zh_about: "4 KiB std140 UBO 混合 vec3/vec4/float/mat4 对齐，VS/FS 运行时动态下标访问",
        en_about: "4 KiB std140 UBO mixed vec3/vec4/float/mat4 alignment with VS/FS dynamic indexing",
    },
    FullSpec {
        key: "mem_skinning_bones",
        group: FullGroup::G5UboSkinning,
        unit: "MTris/s",
        reference: 1.8,
        tolerance: 12,
        es2_tolerance: 12,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "32 骨骼 vec4[96] + float 索引",
        es2_note_en: "32-bone vec4[96] + float idx",
        zh: "64 骨骼 4 权重蒙皮",
        en: "64-Bone Skinning",
        zh_about: "64×mat4 骨骼调色板 + 顶点 4 骨骼索引/权重蒙皮，8000 蒙皮三角形 + 深度测试",
        en_about: "64x mat4 bone palette + 4-bone vertex skinning, 8,000 triangles + depth test",
    },
    FullSpec {
        key: "tex_multi_sampler",
        group: FullGroup::G6TexFormats,
        unit: "MTexels/s",
        reference: 142.0,
        tolerance: 4,
        es2_tolerance: 4,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "8 单元并发采样与 NPOT 环绕",
        en: "8-Unit Multi-Sampler",
        zh_about: "同时绑定 8 张 sampler2D（TEXTURE0..7），混合 REPEAT/CLAMP/MIRRORED 与 192×144 NPOT",
        en_about: "8 bound sampler2D units (TEXTURE0..7), REPEAT/CLAMP/MIRRORED and 192x144 NPOT",
    },
    FullSpec {
        key: "tex_formats_swizzle",
        group: FullGroup::G6TexFormats,
        unit: "MTexels/s",
        reference: 120.0,
        tolerance: 4,
        es2_tolerance: 6,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "多纹理格式与通道 Swizzle",
        en: "Formats & Swizzle",
        zh_about: "R8 / RG8 / RGBA8 / SRGB8_ALPHA8 / RGBA16F HDR 纹理 + BGRA/R001 硬件 Swizzle 映射",
        en_about: "R8 / RG8 / RGBA8 / SRGB8_ALPHA8 / RGBA16F HDR textures + BGRA/R001 swizzle",
    },
    FullSpec {
        key: "tex_mipmap_lod",
        group: FullGroup::G6TexFormats,
        unit: "MTexels/s",
        reference: 110.0,
        tolerance: 3,
        es2_tolerance: 4,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "Cube + 自动 Mipmap bias",
        es2_note_en: "Cube + mipmap bias",
        zh: "显式 LOD、texelFetch 与数组/立方体",
        en: "Mipmap/Array/Cube",
        zh_about: "textureLod / textureGrad 显式层级、texelFetch 整数采样、sampler2DArray (4 层) 与 samplerCube",
        en_about: "textureLod / textureGrad explicit mips, texelFetch, sampler2DArray (4) & samplerCube",
    },
    FullSpec {
        key: "compact_tex_fbo_mip",
        group: FullGroup::G6TexFormats,
        unit: "MTexels/s",
        // Provisional v12 target, pending calibration on the reference board.
        reference: 80.0,
        tolerance: 6,
        es2_tolerance: 6,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "紧凑 FBO、动态上传与 Mip",
        en: "Compact FBO, Dynamic Upload & Mip",
        zh_about: "R8/RG8/565/sRGB 渲染、HDR16F 采样、帧中动态上传与 0..3 级 Mip 生成",
        en_about: "R8/RG8/RGB565/SRGB8_A8 FBOs, HDR RGBA16F sample, mid-frame dynamic uploads & mip 0..3 gen",
    },
    FullSpec {
        key: "rop_blend_modes",
        group: FullGroup::G7RopDeriv,
        unit: "MPix/s",
        reference: 115.0,
        tolerance: 4,
        es2_tolerance: 4,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "跳过 MIN/MAX（ES3 核心）",
        es2_note_en: "skips MIN/MAX (ES3 core)",
        zh: "分离混合方程与写掩码",
        en: "Blend Eq & ColorMask",
        zh_about: "独立 RGB/Alpha 因子，ADD / SUBTRACT / REVERSE_SUBTRACT / MIN / MAX 方程与 colorMask",
        en_about: "Separate RGB/A blend factors, ADD/SUB/REV_SUB/MIN/MAX equations and colorMask",
    },
    FullSpec {
        key: "rop_stencil_scissor",
        group: FullGroup::G7RopDeriv,
        unit: "MPix/s",
        reference: 95.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "双面模板测试与 16 裁剪区",
        en: "Stencil & Scissor",
        zh_about: "REPLACE / INCR / INVERT 模板操作、前后分离模板规则 + 深度联动 + 16 个精确 scissor 边界",
        en_about: "REPLACE/INCR/INVERT two-sided stencil + depth interaction + 16 scissor regions",
    },
    FullSpec {
        key: "rop_discard_deriv",
        group: FullGroup::G7RopDeriv,
        unit: "MPix/s",
        reference: 48.0,
        tolerance: 5,
        es2_tolerance: 5,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "导数依赖 OES_standard_derivatives",
        es2_note_en: "OES_standard_derivatives",
        zh: "Discard+Early-Z 与屏幕导数",
        en: "Discard & dFdx/dFdy",
        zh_about: "alpha-cutout discard 禁止写入深度（防 Early-Z 错误遮挡）+ dFdx/dFdy/fwidth 梯度可视化",
        en_about: "Alpha-cutout discard depth safety (Early-Z) + dFdx/dFdy/fwidth gradient check",
    },
    FullSpec {
        key: "fbo_mrt_blit",
        group: FullGroup::G8FboMrt,
        unit: "MPix/s",
        reference: 52.0,
        tolerance: 5,
        es2_tolerance: 5,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "4-MRT 延迟解析与 Blit 缩放",
        en: "4-MRT & FBO Blit",
        zh_about: "Pass 1 写入 4 个 MRT（3×RGBA8 + 1×RG16F），Pass 2 采样合成，末尾执行 FBO/Image Blit 缩放",
        en_about: "Pass 1 writes 4 MRT (3xRGBA8 + RG16F), Pass 2 resolves, final Blit 2x scale",
    },
    FullSpec {
        key: "fbo_keep_load",
        group: FullGroup::G8FboMrt,
        unit: "MPix/s",
        reference: 74.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "TBDR 跨 Pass Keep-Load 保留",
        en: "FBO Keep-Load",
        zh_about: "Pass 1 写 FBO A → Pass 2 切 FBO B 强制 TBDR 刷出 → Pass 3 无 Clear 重绑 FBO A 保留色彩与深度叠加",
        en_about: "Pass 1 FBO A -> Pass 2 FBO B TBDR flush -> Pass 3 LOAD_OP_LOAD FBO A color+depth",
    },
    FullSpec {
        key: "geom_instancing_id",
        group: FullGroup::G9GeomInstancing,
        unit: "MTris/s",
        reference: 2.4,
        tolerance: 4,
        es2_tolerance: 4,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "硬件实例化与混合顶点格式",
        en: "Instancing & Attrs",
        zh_about: "gl_InstanceID/gl_VertexID、divisor=1 与 divisor=2、FLOAT/HALF_FLOAT/UNORM8 混合属性与 flat 着色",
        en_about: "gl_InstanceID/gl_VertexID, divisor=1 & 2, FLOAT/HALF_FLOAT/UNORM8 attrs & flat",
    },
    FullSpec {
        key: "geom_indexed_restart",
        group: FullGroup::G9GeomInstancing,
        unit: "MTris/s",
        reference: 2.9,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "16 位索引 + CW/CCW 剔除",
        es2_note_en: "16-bit indices + CW/CCW cull",
        zh: "32 位索引与图元重启剔除",
        en: "Indexed & Restart",
        zh_about: "UNSIGNED_INT/SHORT 索引缓冲、Primitive Restart 三角带断缝、CW/CCW 背面剔除切换",
        en_about: "32-bit/16-bit index buffer, primitive restart strip gaps, CW/CCW backface cull",
    },
    FullSpec {
        key: "u32_index_multivbo_fmt",
        group: FullGroup::G9GeomInstancing,
        unit: "MTris/s",
        // Provisional v12 target, pending calibration on the reference board.
        reference: 2.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "32 位索引与四流混合格式",
        en: "u32 Index & 4-VBO Packed Formats",
        zh_about: ">65536 顶点 u32 索引 + 4 独立 VBO（HALF/SNORM16/UNORM16/实例 UNORM8）",
        en_about: ">65,536-vert u32 indices + 4 SoA VBOs (HALF_FLOAT, SNORM16, UNORM16, instanced UNORM8)",
    },
    FullSpec {
        key: "ext_fbfetch_blend",
        group: FullGroup::G10ExtAccel,
        unit: "MPix/s",
        reference: 40.0,
        tolerance: 5,
        es2_tolerance: 5,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "帧缓冲回读非线混合",
        en: "FB-Fetch Nonlinear Blend",
        zh_about: "4 层非线性帧缓冲依赖混合；支持时走 EXT_framebuffer_fetch / Subpass 单 Pass，否则双 FBO 乒乓回退",
        en_about: "4-layer nonlinear FB-dependent blend: single-pass fbfetch/subpass or ping-pong FBO fallback",
    },
    FullSpec {
        key: "ext_copy_subrect",
        group: FullGroup::G10ExtAccel,
        unit: "MPix/s",
        reference: 65.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "子矩形纹理链式拷贝",
        en: "Sub-Rect Image Copy",
        zh_about: "12 次非对齐/重叠子矩形链式拷贝；支持时走 CopyImageSubData / vkCmdCopyImage，否则 Blit/Quad 回退",
        en_about: "12 chained unaligned/overlapping sub-rect copies: CopyImageSubData/vkCmdCopyImage or Blit/Quad",
    },
    FullSpec {
        key: "rop_blend_extended",
        group: FullGroup::G10ExtAccel,
        unit: "MPix/s",
        reference: 90.0,
        tolerance: 5,
        es2_tolerance: 5,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "常量色与双源扩展混合",
        en: "Const & Dual-Src Blend",
        zh_about:
            "6 层四象限常量色/透明与双源每通道混合；支持时走 EXT_blend_func_extended / dualSrcBlend，否则双 Draw 回退",
        en_about: "6-layer 4-quadrant constant-color/alpha & dual-source blend: 1-draw dual-src or 2-draw fallback",
    },
    FullSpec {
        key: "fbo_multipass_chain",
        group: FullGroup::G11EngineFramegraph,
        unit: "MPix/s",
        reference: 28.0,
        tolerance: 6,
        es2_tolerance: 6,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "12-Pass 引擎多目标帧图",
        en: "12-Pass Frame-Graph",
        zh_about: "3D 主场景 → 降采样 → 亮部提取 → 4-Pass 高斯模糊 → Keep-Load 泛光与深度叠加 → 裁剪调色 → 上采样",
        en_about: "3D scene -> downsample -> bright pass -> 4-pass blur -> Keep-Load bloom & depth -> grade -> upscale",
    },
    FullSpec {
        key: "stream_dynamic_draw",
        group: FullGroup::G11EngineFramegraph,
        unit: "MTris/s",
        reference: 1.8,
        tolerance: 6,
        es2_tolerance: 6,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "流式动态顶点与多 Draw",
        en: "Streaming Dynamic Draws",
        zh_about: "每 Pass 重建 28B 紧凑顶点（含 SNORM8 法线）流式上传，32 次独立 Draw 切换 4 纹理与 Uniform",
        en_about:
            "Per-pass 28B compact dynamic VBO streaming (SNORM8 normals) across 32 draws with 4-tex & uniform churn",
    },
    FullSpec {
        key: "shader_ubershader",
        group: FullGroup::G11EngineFramegraph,
        unit: "MPix/s",
        reference: 22.0,
        tolerance: 6,
        es2_tolerance: 6,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "浮点标志位分支",
        es2_note_en: "float-packed flags",
        zh: "高寄存器压力超级着色器",
        en: "Heavy Ubershader",
        zh_about: "16 块 6144 三角形网格按 4 组特征掩码切换：4 骨骼蒙皮、3 光源、双高光+菲涅尔、指数雾与 3×3 调色矩阵",
        en_about:
            "16 tiles (6,144 tris) cycling 4 feature masks: 4-bone skinning, 3 lights, spec/Fresnel, fog & 3x3 grade",
    },
    FullSpec {
        key: "fbo_feedback_atlas",
        group: FullGroup::G11EngineFramegraph,
        unit: "MPix/s",
        // Provisional raw target (v8 geometry); not yet calibrated on hardware.
        reference: 45.0,
        tolerance: 6,
        es2_tolerance: 6,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "帧缓冲回拷图集",
        en: "Feedback Atlas Copies",
        zh_about: "480×272 生成 → 864×272 图集，6 次子矩形拷贝到独立纹理后立即采样回同一 FBO（仅写 RGB、裁剪、相加/常量色混合），最后合成",
        en_about: "480x272 producer, 864x272 atlas, 6 sub-rect copies sampled straight back (RGB-only, scissor, add/const blend), composite",
    },
    FullSpec {
        key: "stream_split_indexed",
        group: FullGroup::G11EngineFramegraph,
        unit: "MTris/s",
        // Provisional v10 target, pending calibration on the reference board.
        reference: 1.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "双流顶点与变长索引",
        en: "Split Vertex Streams & Dynamic Indices",
        zh_about: "32 次绘制交替上传 28B/36B 和 8B 双流顶点，切换连续与稀疏的 16 位索引",
        en_about: "32 draws streaming 28B/36B + 8B vertex records and variable dense and sparse 16-bit indices",
    },
    FullSpec {
        key: "packed16_fbo_es2",
        group: FullGroup::G11EngineFramegraph,
        unit: "MPix/s",
        // Provisional v11 target, pending calibration on the reference board.
        reference: 45.0,
        tolerance: 8,
        es2_tolerance: 8,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "16 位压缩纹理与 RGB565 FBO",
        en: "Packed 16-bit Tex & RGB565 FBO",
        zh_about: "565/4444/5551 纹理、RGB565 离屏 FBO、6 独立顶点属性及无版本头 GLSL ES 1.00 习惯写法",
        en_about: "565/4444/5551 textures, RGB565 FBO, 6 unpacked attrs, versionless GLSL ES 1.00, gl_FragColor RMW, mat3 col & distance",
    },
    FullSpec {
        key: "multisampler_dynamic_rop",
        group: FullGroup::G11EngineFramegraph,
        unit: "MPix/s",
        // Provisional v11 target, pending calibration on the reference board.
        reference: 48.0,
        tolerance: 4,
        es2_tolerance: 4,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "组合采样器与动态模板常量混合",
        en: "Combined Samplers & Dynamic ROP",
        zh_about: "3 组合采样器（A8B8G8R8 + 单层 2D 数组 FBO）、动态模板参考与常量色混合及三角扇绘制",
        en_about: "3 combined samplers (A8B8G8R8 + 1-layer 2D array FBO), BOTTOM_OF_PIPE dep, dynamic stencil/blend & TRIANGLE_FAN",
    },
    FullSpec {
        key: "voxel_compact_instanced",
        group: FullGroup::G11EngineFramegraph,
        unit: "MTris/s",
        // Provisional v12 target, pending calibration on the reference board.
        reference: 1.5,
        tolerance: 4,
        es2_tolerance: 4,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需 ES 3.0 / Vulkan 1.0",
        es2_note_en: "Requires ES 3.0 / Vulkan 1.0",
        zh: "紧凑体素与实例化",
        en: "Compact Voxel & Instanced Boxes",
        zh_about: "16 静态 + 每帧重建 2 动态块（12B 整型顶点）、flat/discard 与同 Pass 24 实例盒",
        en_about: "16 static + 2 dynamic chunks/frame (12B compact ints), flat/discard & 24 instanced boxes in one pass",
    },
    FullSpec {
        key: "shader_reg_pressure",
        group: FullGroup::G12HwFeatures,
        unit: "MPix/s",
        // v4.1 calibration: R36MAX2, Mesa 26.3.2 — Panfrost GLES 0.067–0.091 MPix/s,
        // PanVK 0.191 MPix/s (provisional v4 value was 4.0).
        reference: 0.10,
        tolerance: 4,
        es2_tolerance: 6,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "超高寄存器压力",
        en: "Register Pressure",
        zh_about: "80 个独立浮点值同时存活 × 6 轮非线性置换混合，逼出寄存器溢出与调度瓶颈",
        en_about: "80 independent live floats x 6 non-linear permuted rounds: register spill & scheduling",
    },
    FullSpec {
        key: "fbo_msaa_resolve",
        group: FullGroup::G12HwFeatures,
        unit: "MPix/s",
        reference: 45.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.0 多重采样渲染缓冲",
        es2_note_en: "needs GLES 3.0 multisample renderbuffers",
        zh: "4x MSAA 深度混合与解析",
        en: "4x MSAA Resolve",
        zh_about: "4x 多重采样颜色+深度：不透明深度测试与半透明混合，半像素边缘校验真实解析（Blit / Resolve 附件）",
        en_about: "4x MSAA color+depth, depth-tested opaque + blended layers, half-pixel edges verify real resolve",
    },
    FullSpec {
        key: "tex_compressed",
        group: FullGroup::G12HwFeatures,
        unit: "MTexels/s",
        reference: 160.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "ES 2.0 测 ETC1，没有时测 S3TC",
        es2_note_en: "ES 2.0 tests ETC1, or else S3TC",
        zh: "ETC1 / ETC2 / ASTC 压缩纹理",
        en: "ETC1/ETC2 & ASTC Textures",
        zh_about: "硬件解码压缩纹理（ES2: ETC1 或 S3TC；ES3/VK: ETC2 RGB8 + ASTC 4×4 LDR），每像素 8 次采样，无软件回退",
        en_about: "Hardware compressed textures (ES2: ETC1 or S3TC; ES3/VK: ETC2 RGB8 + ASTC 4x4 LDR), 8 taps/px, no SW decode",
    },
    FullSpec {
        key: "tex_3d_array_cube",
        group: FullGroup::G12HwFeatures,
        unit: "MTexels/s",
        reference: 90.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.0 3D/数组/阴影纹理",
        es2_note_en: "needs GLES 3.0 3D/array/shadow textures",
        zh: "3D/数组/立方体与阴影 PCF",
        en: "3D, Array, Cube & PCF",
        zh_about: "3D 三线性、2D 数组、立方体贴图与每 Pass 重绘深度图 3×3 比较采样 PCF",
        en_about: "3D trilinear, 2D array, cubemap and per-pass shadow map with 3x3 compare-sampler PCF",
    },
    FullSpec {
        key: "compute_ssbo",
        group: FullGroup::G12HwFeatures,
        unit: "MPix/s",
        reference: 25.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.1 计算着色器",
        es2_note_en: "needs GLES 3.1 compute shaders",
        zh: "计算着色器与 SSBO",
        en: "Compute & SSBO",
        zh_about: "两级计算着色器：SSBO 写入 → 屏障 → 跨工作组/共享内存读取 → 图像存储 → 片元读取（需 GLES 3.1）",
        en_about: "2-stage compute: SSBO write, barrier, cross-group + shared-memory gather, image store (GLES 3.1)",
    },
    FullSpec {
        key: "api_commands",
        group: FullGroup::G13ApiCommands,
        unit: "K draws/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 85.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "全部 API 命令逐个验证",
        en: "Every API Command",
        zh_about: "逐个调用 API 的全部命令（ES 2.0 142 个、ES 3.1 314 个、Vulkan 1.0 137 个）并核对效果，再测每帧 768 次带独立 Uniform 的绘制",
        en_about: "Calls every command (ES 2.0: 142, ES 3.1: 314, Vulkan 1.0: 137) and checks what it did, then 768 draws with own uniforms",
    },
    FullSpec {
        key: "api_extensions",
        group: FullGroup::G13ApiCommands,
        unit: "features",
        // Mesa with GLES 3.0 on an R36MAX2.
        reference: 175.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "扩展与可选功能逐个试用",
        en: "Extensions in Use",
        zh_about: "驱动声称支持的每个扩展和可选功能都真的用一次，看画面和数据对不对；成绩是真正能用的个数，出错的会列出原因",
        en_about: "Uses each extension and optional feature that the driver offers and looks at what it did; counts those that work and names the others",
    },
    FullSpec {
        key: "program_pipeline",
        group: FullGroup::G13ApiCommands,
        unit: "K draws/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 28.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Na,
        es2_note_zh: "需要 GLES 3.1 程序管线",
        es2_note_en: "needs GLES 3.1 program pipelines",
        zh: "可分离着色器与程序管线",
        en: "Program Pipelines",
        zh_about: "4 个顶点程序与 6 个片元程序各自独立链接，用 24 条程序管线和 glUseProgramStages 自由组合，每帧 768 次绘制",
        en_about: "4 vertex and 6 fragment programs linked apart, combined by 24 pipelines and glUseProgramStages, 768 draws a pass",
    },
    FullSpec {
        key: "tex_layer_update",
        group: FullGroup::G13ApiCommands,
        unit: "MTexels/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 60.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.0 数组纹理",
        es2_note_en: "needs GLES 3.0 array textures",
        zh: "数组纹理逐层更新与拷贝",
        en: "Texture Layer Updates",
        zh_about: "ETC2 数组纹理逐层局部更新，渲染到指定层，再把帧缓冲或图像拷贝到另一数组的各层",
        en_about: "Partial ETC2 uploads into 8 array layers, rendering to single layers and copies into layers of another array",
    },
    FullSpec {
        key: "fbo_ms_texture",
        group: FullGroup::G13ApiCommands,
        unit: "MPix/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 28.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.1 多重采样纹理",
        es2_note_en: "needs GLES 3.1 multisample textures",
        zh: "多重采样纹理逐样本读写",
        en: "Multisample Textures",
        zh_about: "4x 多重采样纹理：用采样掩码给每个样本画不同图案，再在片元着色器里逐样本读取并加权",
        en_about: "4x multisample texture: the sample mask gives each sample its own picture, texelFetch reads and weighs them",
    },
    FullSpec {
        key: "draw_indirect",
        group: FullGroup::G13ApiCommands,
        unit: "K draws/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 47.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.1 间接绘制",
        es2_note_en: "needs GLES 3.1 indirect draws",
        zh: "间接绘制与顶点绑定切换",
        en: "Indirect Draws",
        zh_about: "每帧 384 次间接绘制（有索引与无索引交替，各 2 个实例），参数来自缓冲，每次切换实例缓冲的绑定位置",
        en_about: "384 indirect draws a pass, with and without indices, 2 instances each, moving the instance binding for each draw",
    },
    FullSpec {
        key: "query_fence",
        group: FullGroup::G13ApiCommands,
        unit: "K queries/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 13.5,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.0 查询与栅栏",
        es2_note_en: "needs GLES 3.0 queries and fences",
        zh: "遮挡查询与栅栏同步",
        en: "Occlusion Queries & Fences",
        zh_about: "每帧 256 个遮挡查询，最多 4 帧同时在途，用栅栏等待后取回结果，写进非同步映射的缓冲并画成色块",
        en_about: "256 occlusion queries a pass with 4 passes under way, results guarded by fences and drawn from a streamed buffer",
    },
    FullSpec {
        key: "texel_buffer",
        group: FullGroup::G13ApiCommands,
        unit: "MTexels/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 70.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Na,
        vk: TestMode::Core,
        es2_note_zh: "需要 Vulkan 1.0 纹素缓冲",
        es2_note_en: "needs Vulkan 1.0 texel buffers",
        zh: "纹素缓冲与缓冲写入命令",
        en: "Texel Buffers",
        zh_about: "片元着色器读取 160×120 的纹素缓冲，每帧用拷贝、内联更新和填充三种命令改写，并单独清除深度图像",
        en_about: "Fragment shader reads a 160x120 texel buffer that copy, update and fill commands change; depth image cleared apart",
    },
    FullSpec {
        key: "tex_load_formats",
        group: FullGroup::G14Loading,
        unit: "MTexels/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 28.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "多格式贴图加载",
        en: "Texture Loading",
        zh_about: "每帧新建 8～12 种格式的 256² 贴图，上传、画出来再删掉：进关卡、切场景时的加载开销",
        en_about: "New 256x256 textures in 8 to 12 formats a pass: created, uploaded, drawn and deleted, like when a level loads",
    },
    FullSpec {
        key: "tex_load_mipmaps",
        group: FullGroup::G14Loading,
        unit: "MTexels/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 37.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "加载并生成 Mipmap",
        en: "Loading with Mipmaps",
        zh_about: "每帧新建 4 张 512² 贴图并生成全部 Mipmap，逐级核对前 5 级",
        en_about: "Four new 512x512 textures a pass with all mipmaps made by the driver; the first five levels are checked",
    },
    FullSpec {
        key: "tex_stream_frame",
        group: FullGroup::G14Loading,
        unit: "MTexels/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 25.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "逐帧画面上传",
        en: "Frame Streaming",
        zh_about: "每帧更新 565、5551 和 RGBA8 画面（最大 320×240）再显示，像模拟器和视频播放器；GLES 3.0 另走像素缓冲",
        en_about: "New 565, 5551 and RGBA8 pictures of up to 320x240 for every pass, like emulators and video players; GLES 3.0 also takes a pixel buffer",
    },
    FullSpec {
        key: "fbo_readback",
        group: FullGroup::G14Loading,
        unit: "MPix/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 6.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "回读、改写再上传",
        en: "Readback & Reupload",
        zh_about: "把 320×240 的渲染结果读回内存，由 CPU 改写后重新上传显示：截图、存档缩略图和软件后处理",
        en_about: "Reads a 320x240 picture back, changes it on the CPU and shows it again: screenshots, save thumbnails, software effects",
    },
    FullSpec {
        key: "gpu_roundtrip",
        group: FullGroup::G14Loading,
        unit: "K trips/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 1.6,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "GPU 往返延迟",
        en: "GPU Round Trips",
        zh_about: "每帧 16 次：提交一个很小的绘制，等它完成，用结果决定下一次。测提交与等待的延迟",
        en_about: "16 times a pass: submit a tiny draw, wait for it, and let its result decide the next one; measures latency",
    },
    FullSpec {
        key: "shader_compile",
        group: FullGroup::G14Loading,
        unit: "programs/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 4.9,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "着色器编译",
        en: "Shader Compilation",
        zh_about: "每帧从头编译链接 2 个没有缓存的着色器程序（光照与调色）并立即使用：首次进入场景时的卡顿",
        en_about: "Two shader programs a pass that no cache has seen, compiled, linked and used at once: the stutter of a new scene",
    },
    FullSpec {
        key: "tex_minify",
        group: FullGroup::G15DrawPaths,
        unit: "MPix/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 164.0,
        tolerance: 3,
        es2_tolerance: 3,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "大图缩小显示",
        en: "Minified Pictures",
        zh_about: "两张没有 Mipmap 的 1024×768 大图缩小 1.5 倍叠加：背景图、立绘和高清素材",
        en_about: "Two 1024x768 pictures without mipmaps, shown 1.5 times smaller and mixed: backgrounds and high-resolution art",
    },
    FullSpec {
        key: "state_churn",
        group: FullGroup::G15DrawPaths,
        unit: "K draws/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 33.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "频繁切换状态",
        en: "State Changes",
        zh_about: "每帧 768 次绘制，每次都换贴图、裁剪、深度、模板、混合和环绕方式",
        en_about: "768 draws a pass, each with its own texture, scissor, depth, stencil, blend and wrap state",
    },
    FullSpec {
        key: "client_arrays",
        group: FullGroup::G15DrawPaths,
        unit: "K draws/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 97.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Na,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "内存顶点数组",
        en: "Client-Side Arrays",
        zh_about: "顶点和索引直接放在程序内存里，用扇形、带状和索引方式画 768 次：老游戏和移植作品的常见写法",
        en_about: "768 fans, strips and indexed draws whose vertices lie in the memory of the program, as older games and ports do",
    },
    FullSpec {
        key: "geom_points_lines",
        group: FullGroup::G15DrawPaths,
        unit: "MPrims/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 2.35,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "点与线",
        en: "Points & Lines",
        zh_about: "每帧重新上传并绘制 1024 个带 gl_PointCoord 的点和 6144 条线：粒子、网格和调试线框",
        en_about: "1,024 points with gl_PointCoord and 6,144 lines from new vertices a pass: particles, grids and wire frames",
    },
    FullSpec {
        key: "fbo_copy_grab",
        group: FullGroup::G15DrawPaths,
        unit: "K copies/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 1.2,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Core,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "",
        es2_note_en: "",
        zh: "画面抓取与折射",
        en: "Screen Grabs",
        zh_about: "每帧 47 次：把刚画好的一块屏幕拷贝成贴图，再用它画下一块，每步都依赖上一步",
        en_about: "47 times a pass: copies a part of the screen that was just drawn to a texture and draws the next part with it",
    },
    FullSpec {
        key: "fbo_shadow_map",
        group: FullGroup::G15DrawPaths,
        unit: "MPix/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 420.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Reduced,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "深度打包进 RGBA8",
        es2_note_en: "depth packed into RGBA8",
        zh: "阴影贴图",
        en: "Shadow Map",
        zh_about: "先把 96 个遮挡物只画进 1024² 深度图，再用硬件比较采样决定每个像素的明暗",
        en_about: "96 casters drawn to a 1024x1024 depth map without colors, then lookups that compare decide on light and shadow",
    },
    FullSpec {
        key: "fbo_hdr_blend",
        group: FullGroup::G15DrawPaths,
        unit: "MPix/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 137.0,
        tolerance: 2,
        es2_tolerance: 2,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.0 浮点渲染目标",
        es2_note_en: "needs GLES 3.0 float targets",
        zh: "HDR 光照叠加",
        en: "HDR Light Blending",
        zh_about: "6 层光照叠加到 RGBA16F，降采样（GLES 用 R11F_G11F_B10F），再做色调映射",
        en_about: "Six layers of light added up in RGBA16F, downsampled (GLES: to R11F_G11F_B10F) and tone mapped",
    },
    FullSpec {
        key: "ubo_stream",
        group: FullGroup::G15DrawPaths,
        unit: "K draws/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 17.5,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.0 Uniform 缓冲",
        es2_note_en: "needs GLES 3.0 uniform buffers",
        zh: "Uniform 缓冲流式更新",
        en: "Uniform Streaming",
        zh_about: "768 次绘制各用一块新的 Uniform 数据，轮流用几种常见写法：局部写入、重建、映射、环形缓冲；Vulkan 用动态偏移、推送常量和新描述符集",
        en_about: "768 draws with a new uniform block each, in turn by sub-data, new storage, mapping and a ring; Vulkan: dynamic offsets, push constants, new sets",
    },
    FullSpec {
        key: "compute_image",
        group: FullGroup::G16Compute,
        unit: "MPix/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 91.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.1 计算着色器",
        es2_note_en: "needs GLES 3.1 compute shaders",
        zh: "计算着色器读写图像",
        en: "Compute Images",
        zh_about: "4 个计算步骤：写入 RGBA8 图像、读图做十字模糊、写入 R32F 并原地更新，最后画到屏幕",
        en_about: "Four compute steps: fill an RGBA8 image, blur it through image loads, write an R32F image and change it in place",
    },
    FullSpec {
        key: "compute_dispatches",
        group: FullGroup::G16Compute,
        unit: "K dispatches/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 6.5,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Core,
        es2_note_zh: "需要 GLES 3.1 计算着色器",
        es2_note_en: "needs GLES 3.1 compute shaders",
        zh: "连续小计算任务",
        en: "Small Dispatches",
        zh_about: "每帧 128 个很小的计算任务，每个都要等上一个的结果，最后的数据直接当顶点属性画出来",
        en_about: "128 tiny dispatches a pass, each of which reads what the last one wrote; the result is drawn as vertex attributes",
    },
    FullSpec {
        key: "transform_feedback",
        group: FullGroup::G16Compute,
        unit: "K verts/s",
        // Mesa on an R36MAX2 at 1008/480 MHz, median of three runs.
        reference: 1160.0,
        tolerance: 1,
        es2_tolerance: 1,
        es2: TestMode::Na,
        es3: TestMode::Core,
        vk: TestMode::Na,
        es2_note_zh: "需要 GLES 3.0 变换反馈",
        es2_note_en: "needs GLES 3.0 transform feedback",
        zh: "变换反馈粒子",
        en: "Transform Feedback",
        zh_about: "24 组粒子各 128 个，由顶点着色器移动并写回缓冲，再画成点",
        en_about: "24 systems of 128 particles that the vertex shader moves and writes back to a buffer, drawn as points",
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

impl FullTestId {
    pub const ALL: [FullTestId; 64] = [
        FullTestId::AluFp32Trans,
        FullTestId::AluFp32Special,
        FullTestId::CfBranchDiv,
        FullTestId::CfLoopDynamic,
        FullTestId::CfFuncInout,
        FullTestId::CfTernarySelect,
        FullTestId::CfPreprocessor,
        FullTestId::AluIntArith,
        FullTestId::AluBitwisePack,
        FullTestId::MemUboStd140,
        FullTestId::MemSkinningBones,
        FullTestId::TexMultiSampler,
        FullTestId::TexFormatsSwizzle,
        FullTestId::TexMipmapLod,
        FullTestId::CompactTexFboMip,
        FullTestId::RopBlendModes,
        FullTestId::RopStencilScissor,
        FullTestId::RopDiscardDeriv,
        FullTestId::FboMrtBlit,
        FullTestId::FboKeepLoad,
        FullTestId::GeomInstancingId,
        FullTestId::GeomIndexedRestart,
        FullTestId::U32IndexMultivboFmt,
        FullTestId::ExtFbfetchBlend,
        FullTestId::ExtCopySubrect,
        FullTestId::RopBlendExtended,
        FullTestId::FboMultipassChain,
        FullTestId::StreamDynamicDraw,
        FullTestId::ShaderUbershader,
        FullTestId::FboFeedbackAtlas,
        FullTestId::StreamSplitIndexed,
        FullTestId::Packed16FboEs2,
        FullTestId::MultisamplerDynamicRop,
        FullTestId::VoxelCompactInstanced,
        FullTestId::ShaderRegPressure,
        FullTestId::FboMsaaResolve,
        FullTestId::TexCompressed,
        FullTestId::Tex3dArrayCube,
        FullTestId::ComputeSsbo,
        FullTestId::ApiCommands,
        FullTestId::ApiExtensions,
        FullTestId::ProgramPipeline,
        FullTestId::TexLayerUpdate,
        FullTestId::FboMsTexture,
        FullTestId::DrawIndirect,
        FullTestId::QueryFence,
        FullTestId::TexelBuffer,
        FullTestId::TexLoadFormats,
        FullTestId::TexLoadMipmaps,
        FullTestId::TexStreamFrame,
        FullTestId::FboReadback,
        FullTestId::GpuRoundtrip,
        FullTestId::ShaderCompile,
        FullTestId::TexMinify,
        FullTestId::StateChurn,
        FullTestId::ClientArrays,
        FullTestId::GeomPointsLines,
        FullTestId::FboCopyGrab,
        FullTestId::FboShadowMap,
        FullTestId::FboHdrBlend,
        FullTestId::UboStream,
        FullTestId::ComputeImage,
        FullTestId::ComputeDispatches,
        FullTestId::TransformFeedback,
    ];

    pub fn spec(self) -> &'static FullSpec {
        &FULL_SPECS[self as usize]
    }

    pub fn key(self) -> &'static str {
        self.spec().key
    }

    pub fn from_key(key: &str) -> Option<FullTestId> {
        FullTestId::ALL.into_iter().find(|id| id.key() == key)
    }

    pub fn mode_for(self, api: GraphicsApi) -> TestMode {
        let s = self.spec();
        match api {
            GraphicsApi::Gles2 => s.es2,
            GraphicsApi::Gles3 => s.es3,
            GraphicsApi::Vulkan => s.vk,
        }
    }

    #[allow(dead_code)]
    pub fn tolerance_for(self, api: GraphicsApi) -> u8 {
        let s = self.spec();
        if api == GraphicsApi::Gles2 {
            s.es2_tolerance
        } else {
            s.tolerance
        }
    }

    pub fn applicable_count(api: GraphicsApi) -> usize {
        FullTestId::ALL.into_iter().filter(|&t| BenchTest::Full(t).mode_here(api).is_applicable()).count()
    }
}

impl BenchTest {
    pub fn for_suite(suite: Suite) -> Vec<BenchTest> {
        match suite {
            Suite::Basic => TestId::ALL.into_iter().map(BenchTest::Basic).collect(),
            Suite::Full => FullTestId::ALL.into_iter().map(BenchTest::Full).collect(),
        }
    }

    pub fn from_key(key: &str) -> Option<BenchTest> {
        TestId::from_key(key).map(BenchTest::Basic).or_else(|| FullTestId::from_key(key).map(BenchTest::Full))
    }

    pub fn key(self) -> &'static str {
        match self {
            BenchTest::Basic(id) => id.key(),
            BenchTest::Full(id) => id.key(),
        }
    }

    pub fn suite(self) -> Suite {
        match self {
            BenchTest::Basic(_) => Suite::Basic,
            BenchTest::Full(_) => Suite::Full,
        }
    }

    pub fn group_id(self) -> &'static str {
        match self {
            BenchTest::Basic(_) => "basic",
            BenchTest::Full(id) => id.spec().group.spec().id,
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            BenchTest::Basic(id) => id.spec().unit,
            BenchTest::Full(id) => id.spec().unit,
        }
    }

    pub fn reference(self) -> f64 {
        match self {
            BenchTest::Basic(id) => id.spec().reference,
            BenchTest::Full(id) => id.spec().reference,
        }
    }

    /// The `BENCH_VERSION` that gave this test its present workload. Runs of
    /// that version and later ones measure the same thing. Version 2 came with
    /// the app's 0.2, version 12 with 0.3, version 13 with 0.4, version 14
    /// with 0.5 and version 15 with 0.6.
    pub fn since(self) -> u32 {
        match self {
            BenchTest::Basic(_) => 2,
            BenchTest::Full(FullTestId::ApiExtensions) => 15,
            BenchTest::Full(id) => match id.spec().group {
                FullGroup::G14Loading | FullGroup::G15DrawPaths | FullGroup::G16Compute => 14,
                FullGroup::G13ApiCommands => 13,
                _ => 12,
            },
        }
    }

    #[allow(dead_code)]
    pub fn tolerance_for(self, api: GraphicsApi) -> u8 {
        match self {
            BenchTest::Basic(id) => id.spec().tolerance,
            BenchTest::Full(id) => id.tolerance_for(api),
        }
    }

    pub fn mode_for(self, api: GraphicsApi) -> TestMode {
        match self {
            BenchTest::Basic(_) => TestMode::Core,
            BenchTest::Full(id) => id.mode_for(api),
        }
    }

    /// The same on the system that this program runs on. Only Linux has
    /// drivers of OpenGL ES that can be asked for their extensions. What stands
    /// in for them elsewhere, which is OpenGL or a browser, has others.
    pub fn mode_here(self, api: GraphicsApi) -> TestMode {
        let has_extensions = api == GraphicsApi::Vulkan || cfg!(target_os = "linux");
        if self == BenchTest::Full(FullTestId::ApiExtensions) && !has_extensions {
            TestMode::Na
        } else {
            self.mode_for(api)
        }
    }

    pub fn zh(self) -> &'static str {
        match self {
            BenchTest::Basic(id) => id.spec().zh,
            BenchTest::Full(id) => id.spec().zh,
        }
    }

    pub fn en(self) -> &'static str {
        match self {
            BenchTest::Basic(id) => id.spec().en,
            BenchTest::Full(id) => id.spec().en,
        }
    }

    pub fn zh_about(self) -> &'static str {
        match self {
            BenchTest::Basic(id) => id.spec().zh_about,
            BenchTest::Full(id) => id.spec().zh_about,
        }
    }

    pub fn en_about(self) -> &'static str {
        match self {
            BenchTest::Basic(id) => id.spec().en_about,
            BenchTest::Full(id) => id.spec().en_about,
        }
    }

    /// Short `(zh, en)` explanation shown when this test is `TestMode::Na` on `api`.
    pub fn na_note(self, api: GraphicsApi) -> (&'static str, &'static str) {
        match (self, api) {
            (BenchTest::Full(id), GraphicsApi::Gles2) if !id.spec().es2_note_zh.is_empty() => {
                (id.spec().es2_note_zh, id.spec().es2_note_en)
            }
            (BenchTest::Full(FullTestId::CfPreprocessor), GraphicsApi::Vulkan) => (
                "Vulkan 使用预编译 SPIR-V，无运行时 GLSL 预处理",
                "Vulkan uses precompiled SPIR-V (no runtime GLSL preprocessor)",
            ),
            (BenchTest::Full(FullTestId::ProgramPipeline), GraphicsApi::Vulkan) => {
                ("Vulkan 的管线总是包含全部着色器阶段", "A Vulkan pipeline always has all shader stages")
            }
            (BenchTest::Full(FullTestId::TexelBuffer), GraphicsApi::Gles3) => {
                ("GLES 3.1 没有纹素缓冲", "GLES 3.1 has no texel buffers")
            }
            (BenchTest::Full(FullTestId::ClientArrays), GraphicsApi::Vulkan) => {
                ("Vulkan 的顶点只能放在缓冲里", "Vulkan takes vertices from buffers only")
            }
            (BenchTest::Full(FullTestId::ApiExtensions), _) => (
                "这个系统上没有 GLES 驱动，代替它的接口有另一套扩展",
                "What stands in for a GLES driver on this system has other extensions",
            ),
            (BenchTest::Full(FullTestId::TransformFeedback), GraphicsApi::Vulkan) => {
                ("Vulkan 1.0 核心没有变换反馈", "Vulkan 1.0 has no transform feedback in its core")
            }
            _ => ("此测试在当前 API 下不适用", "Not applicable on this API"),
        }
    }
}

/// `1000 × value / reference` for Basic tests.
pub fn score(id: TestId, value: f64) -> f64 {
    score_raw(id.spec().reference, value)
}

/// `1000 × value / reference` for Full tests.
pub fn score_full(id: FullTestId, value: f64) -> f64 {
    score_raw(id.spec().reference, value)
}

/// `1000 × value / reference` for any test.
pub fn score_test(test: BenchTest, value: f64) -> f64 {
    score_raw(test.reference(), value)
}

fn score_raw(reference: f64, value: f64) -> f64 {
    if value.is_finite() && value > 0.0 && reference > 0.0 {
        1000.0 * value / reference
    } else {
        0.0
    }
}

/// The weighted geometric mean of all six Basic scores, or `None` unless every test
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

/// Computes effective normalized weights for the Full tests that apply, which
/// may be those of one API or those that two have in common. Each group splits
/// its weight evenly across its tests among them, and if an entire group is
/// N/A (such as G4 on GLES 2.0), remaining weights normalize to 1.0.
pub fn full_weights(applies: impl Fn(FullTestId) -> bool) -> Vec<(FullTestId, f64)> {
    let mut raw: Vec<(FullTestId, f64)> = Vec::new();
    let mut total_group_w = 0.0;
    for g in FullGroup::ALL {
        let tests: Vec<FullTestId> =
            FullTestId::ALL.into_iter().filter(|&t| t.spec().group == g && applies(t)).collect();
        if tests.is_empty() {
            continue;
        }
        let gw = g.spec().weight;
        total_group_w += gw;
        let each = gw / tests.len() as f64;
        for t in tests {
            raw.push((t, each));
        }
    }
    if total_group_w > 0.0 {
        for (_, w) in &mut raw {
            *w /= total_group_w;
        }
    }
    raw
}

/// Computes `(official_composite, partial_composite)` for the Full suite from
/// the scores and the weights of all tests that apply.
///
/// - `official_composite` is `Some(...)` only when EVERY applicable test has a positive score.
/// - `partial_composite` is the weighted geometric mean of all passing applicable tests
///   (useful during driver Bring-Up like `gizlet/g31` when 19/21 pass).
pub fn full_composites(weights: &[(FullTestId, f64)], scores: &[(FullTestId, f64)]) -> (Option<f64>, Option<f64>) {
    if weights.is_empty() {
        return (None, None);
    }
    let mut all_present = true;
    let mut pass_w = 0.0;
    let mut pass_sum = 0.0;
    for (id, w) in weights {
        match scores.iter().find(|(sid, _)| sid == id).map(|(_, v)| *v) {
            Some(v) if v.is_finite() && v > 0.0 => {
                pass_w += *w;
                pass_sum += *w * v.ln();
            }
            _ => {
                all_present = false;
            }
        }
    }
    let partial = if pass_w > 0.0 { Some((pass_sum / pass_w).exp()) } else { None };
    let official = if all_present { partial } else { None };
    (official, partial)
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

/// Like `percent`, but `×12` where a percentage would be hard to read.
pub fn times(a: f64, b: f64) -> String {
    if a.is_finite() && b > 0.0 && a / b >= 3.0 {
        let ratio = a / b;
        if ratio < 10.0 {
            format!("×{ratio:.1}")
        } else {
            format!("×{ratio:.0}")
        }
    } else {
        percent(a, b)
    }
}

/// A raw value with enough digits to compare.
pub fn format_value(value: f64) -> String {
    // A count has no fractions.
    if value >= 100.0 || value.fract() == 0.0 {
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

    fn weights_of(api: GraphicsApi) -> Vec<(FullTestId, f64)> {
        full_weights(|t| t.mode_for(api).is_applicable())
    }

    #[test]
    fn weights_sum_to_one() {
        let sum: f64 = TestId::ALL.iter().map(|id| id.spec().weight).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        let group_sum: f64 = FullGroup::ALL.iter().map(|g| g.spec().weight).sum();
        assert!((group_sum - 1.0).abs() < 1e-9);
        for api in GraphicsApi::ALL {
            let wsum: f64 = weights_of(api).iter().map(|(_, w)| *w).sum();
            assert!((wsum - 1.0).abs() < 1e-9, "{api:?} weight sum {wsum}");
        }
    }

    #[test]
    fn full_applicability_matches_spec() {
        assert_eq!(FullGroup::ALL.len(), 16);
        assert_eq!(FullTestId::ALL.len(), 64);
        let count = |api| FullTestId::ALL.iter().filter(|t| t.mode_for(api).is_applicable()).count();
        assert_eq!(GraphicsApi::ALL.map(count), [42, 63, 60]);
        // The extensions of OpenGL ES are not for everybody.
        let others = usize::from(!cfg!(target_os = "linux"));
        assert_eq!(GraphicsApi::ALL.map(FullTestId::applicable_count), [42 - others, 63 - others, 60]);
        let es2_core = FullTestId::ALL.iter().filter(|t| t.mode_for(GraphicsApi::Gles2) == TestMode::Core).count();
        let es2_red = FullTestId::ALL.iter().filter(|t| t.mode_for(GraphicsApi::Gles2) == TestMode::Reduced).count();
        let es2_na = FullTestId::ALL.iter().filter(|t| t.mode_for(GraphicsApi::Gles2) == TestMode::Na).count();
        assert_eq!((es2_core, es2_red, es2_na), (33, 9, 22));
        for id in [FullTestId::VoxelCompactInstanced, FullTestId::U32IndexMultivboFmt, FullTestId::CompactTexFboMip] {
            assert_eq!(id.mode_for(GraphicsApi::Gles2), TestMode::Na);
            assert_eq!(id.mode_for(GraphicsApi::Gles3), TestMode::Core);
            assert_eq!(id.mode_for(GraphicsApi::Vulkan), TestMode::Core);
        }
        assert_eq!(FullTestId::CfPreprocessor.mode_for(GraphicsApi::Gles2), TestMode::Core);
        assert_eq!(FullTestId::CfPreprocessor.mode_for(GraphicsApi::Gles3), TestMode::Core);
        assert_eq!(FullTestId::CfPreprocessor.mode_for(GraphicsApi::Vulkan), TestMode::Na);
        for id in [
            FullTestId::ExtFbfetchBlend,
            FullTestId::ExtCopySubrect,
            FullTestId::RopBlendExtended,
            FullTestId::FboMultipassChain,
            FullTestId::StreamDynamicDraw,
            FullTestId::FboFeedbackAtlas,
            FullTestId::StreamSplitIndexed,
            FullTestId::Packed16FboEs2,
            FullTestId::MultisamplerDynamicRop,
            FullTestId::TexCompressed,
        ] {
            assert_eq!(id.mode_for(GraphicsApi::Gles2), TestMode::Core);
            assert_eq!(id.mode_for(GraphicsApi::Gles3), TestMode::Core);
            assert_eq!(id.mode_for(GraphicsApi::Vulkan), TestMode::Core);
        }
        assert_eq!(FullTestId::ShaderUbershader.mode_for(GraphicsApi::Gles2), TestMode::Reduced);
        assert_eq!(FullTestId::ShaderUbershader.mode_for(GraphicsApi::Gles3), TestMode::Core);
        assert_eq!(FullTestId::ShaderUbershader.mode_for(GraphicsApi::Vulkan), TestMode::Core);
    }

    #[test]
    fn reference_values_score_one_thousand() {
        let all: Vec<_> = TestId::ALL.iter().map(|&id| (id, score(id, id.spec().reference))).collect();
        for (_, s) in &all {
            assert!((s - 1000.0).abs() < 1e-9);
        }
        assert!((composite(&all).unwrap() - 1000.0).abs() < 1e-6);

        for api in GraphicsApi::ALL {
            let full_scores: Vec<_> = FullTestId::ALL
                .iter()
                .filter(|t| t.mode_for(api).is_applicable())
                .map(|&id| (id, score_full(id, id.spec().reference)))
                .collect();
            let (official, partial) = full_composites(&weights_of(api), &full_scores);
            assert!((official.unwrap() - 1000.0).abs() < 1e-6);
            assert!((partial.unwrap() - 1000.0).abs() < 1e-6);
        }
    }

    #[test]
    fn full_partial_composite_preserved_on_failure() {
        let mut scores: Vec<_> = FullTestId::ALL.iter().map(|&id| (id, 900.0)).collect();
        scores.iter_mut().find(|(id, _)| *id == FullTestId::FboKeepLoad).unwrap().1 = 0.0;
        let (official, partial) = full_composites(&weights_of(GraphicsApi::Gles3), &scores);
        assert!(official.is_none());
        assert!((partial.unwrap() - 900.0).abs() < 1e-6);
    }

    #[test]
    fn composite_ratio_does_not_depend_on_references() {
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
            assert_eq!(BenchTest::from_key(id.key()), Some(BenchTest::Basic(id)));
        }
        for id in FullTestId::ALL {
            assert_eq!(FullTestId::from_key(id.key()), Some(id));
            assert_eq!(BenchTest::from_key(id.key()), Some(BenchTest::Full(id)));
        }
        assert_eq!(percent(110.0, 100.0), "+10%");
        assert_eq!(percent(90.0, 100.0), "-10%");
        assert_eq!(percent(100.2, 100.0), "±0%");
        assert_eq!(times(110.0, 100.0), "+10%");
        assert_eq!(times(40.0, 100.0), "-60%");
        assert_eq!(times(456.0, 100.0), "×4.6");
        assert_eq!(times(2_345.0, 100.0), "×23");
        assert_eq!(times(1.0, 0.0), "—");
    }
}
