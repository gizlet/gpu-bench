//! Asks a driver what it offers beyond the commands of its version. Nothing here
//! proves that it works: the tests look at that.

use super::gles_ffi::*;
use super::vulkan_ffi::*;
use super::vulkan_table::{vk, Commands};
use crate::features::DriverFeatures;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::ptr::null;

// ---- OpenGL ES ----

/// Formats with a size that OpenGL ES 3.1 or an extension of it has.
const GL_FORMATS: &[(&str, GLenum)] = &[
    ("R8", 0x8229),
    ("R8_SNORM", 0x8F94),
    ("R16", 0x822A),
    ("R16_SNORM", 0x8F98),
    ("RG8", 0x822B),
    ("RG8_SNORM", 0x8F95),
    ("RG16", 0x822C),
    ("RG16_SNORM", 0x8F99),
    ("RGB8", 0x8051),
    ("RGB8_SNORM", 0x8F96),
    ("RGB16", 0x8054),
    ("RGB565", 0x8D62),
    ("RGBA4", 0x8056),
    ("RGB5_A1", 0x8057),
    ("RGBA8", 0x8058),
    ("RGBA8_SNORM", 0x8F97),
    ("RGBA16", 0x805B),
    ("RGBA16_SNORM", 0x8F9B),
    ("RGB10_A2", 0x8059),
    ("RGB10_A2UI", 0x906F),
    ("BGRA8", 0x93A1),
    ("SR8", 0x8FBD),
    ("SRG8", 0x8FBE),
    ("SRGB8", 0x8C41),
    ("SRGB8_ALPHA8", 0x8C43),
    ("R16F", 0x822D),
    ("RG16F", 0x822F),
    ("RGB16F", 0x881B),
    ("RGBA16F", 0x881A),
    ("R32F", 0x822E),
    ("RG32F", 0x8230),
    ("RGB32F", 0x8815),
    ("RGBA32F", 0x8814),
    ("R11F_G11F_B10F", 0x8C3A),
    ("RGB9_E5", 0x8C3D),
    ("R8I", 0x8231),
    ("R8UI", 0x8232),
    ("R16I", 0x8233),
    ("R16UI", 0x8234),
    ("R32I", 0x8235),
    ("R32UI", 0x8236),
    ("RG8I", 0x8237),
    ("RG8UI", 0x8238),
    ("RG16I", 0x8239),
    ("RG16UI", 0x823A),
    ("RG32I", 0x823B),
    ("RG32UI", 0x823C),
    ("RGB8I", 0x8D8F),
    ("RGB8UI", 0x8D7D),
    ("RGB16I", 0x8D89),
    ("RGB16UI", 0x8D77),
    ("RGB32I", 0x8D83),
    ("RGB32UI", 0x8D71),
    ("RGBA8I", 0x8D8E),
    ("RGBA8UI", 0x8D7C),
    ("RGBA16I", 0x8D88),
    ("RGBA16UI", 0x8D76),
    ("RGBA32I", 0x8D82),
    ("RGBA32UI", 0x8D70),
    ("DEPTH_COMPONENT16", 0x81A5),
    ("DEPTH_COMPONENT24", 0x81A6),
    ("DEPTH_COMPONENT32F", 0x8CAC),
    ("DEPTH24_STENCIL8", 0x88F0),
    ("DEPTH32F_STENCIL8", 0x8CAD),
    ("STENCIL_INDEX8", 0x8D48),
    ("COMPRESSED_R11_EAC", 0x9270),
    ("COMPRESSED_SIGNED_R11_EAC", 0x9271),
    ("COMPRESSED_RG11_EAC", 0x9272),
    ("COMPRESSED_SIGNED_RG11_EAC", 0x9273),
    ("COMPRESSED_RGB8_ETC2", 0x9274),
    ("COMPRESSED_SRGB8_ETC2", 0x9275),
    ("COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2", 0x9276),
    ("COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2", 0x9277),
    ("COMPRESSED_RGBA8_ETC2_EAC", 0x9278),
    ("COMPRESSED_SRGB8_ALPHA8_ETC2_EAC", 0x9279),
    ("COMPRESSED_RGB_S3TC_DXT1", 0x83F0),
    ("COMPRESSED_RGBA_S3TC_DXT1", 0x83F1),
    ("COMPRESSED_RGBA_S3TC_DXT3", 0x83F2),
    ("COMPRESSED_RGBA_S3TC_DXT5", 0x83F3),
    ("COMPRESSED_SRGB_S3TC_DXT1", 0x8C4C),
    ("COMPRESSED_SRGB_ALPHA_S3TC_DXT1", 0x8C4D),
    ("COMPRESSED_SRGB_ALPHA_S3TC_DXT3", 0x8C4E),
    ("COMPRESSED_SRGB_ALPHA_S3TC_DXT5", 0x8C4F),
    ("COMPRESSED_RED_RGTC1", 0x8DBB),
    ("COMPRESSED_SIGNED_RED_RGTC1", 0x8DBC),
    ("COMPRESSED_RED_GREEN_RGTC2", 0x8DBD),
    ("COMPRESSED_SIGNED_RED_GREEN_RGTC2", 0x8DBE),
    ("COMPRESSED_RGBA_BPTC_UNORM", 0x8E8C),
    ("COMPRESSED_SRGB_ALPHA_BPTC_UNORM", 0x8E8D),
    ("COMPRESSED_RGB_BPTC_SIGNED_FLOAT", 0x8E8E),
    ("COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT", 0x8E8F),
    ("COMPRESSED_RGBA_ASTC_4x4", 0x93B0),
    ("COMPRESSED_RGBA_ASTC_5x4", 0x93B1),
    ("COMPRESSED_RGBA_ASTC_5x5", 0x93B2),
    ("COMPRESSED_RGBA_ASTC_6x5", 0x93B3),
    ("COMPRESSED_RGBA_ASTC_6x6", 0x93B4),
    ("COMPRESSED_RGBA_ASTC_8x5", 0x93B5),
    ("COMPRESSED_RGBA_ASTC_8x6", 0x93B6),
    ("COMPRESSED_RGBA_ASTC_8x8", 0x93B7),
    ("COMPRESSED_RGBA_ASTC_10x5", 0x93B8),
    ("COMPRESSED_RGBA_ASTC_10x6", 0x93B9),
    ("COMPRESSED_RGBA_ASTC_10x8", 0x93BA),
    ("COMPRESSED_RGBA_ASTC_10x10", 0x93BB),
    ("COMPRESSED_RGBA_ASTC_12x10", 0x93BC),
    ("COMPRESSED_RGBA_ASTC_12x12", 0x93BD),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_4x4", 0x93D0),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_5x4", 0x93D1),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_5x5", 0x93D2),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_6x5", 0x93D3),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_6x6", 0x93D4),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_8x5", 0x93D5),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_8x6", 0x93D6),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_8x8", 0x93D7),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_10x5", 0x93D8),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_10x6", 0x93D9),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_10x8", 0x93DA),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_10x10", 0x93DB),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_12x10", 0x93DC),
    ("COMPRESSED_SRGB8_ALPHA8_ASTC_12x12", 0x93DD),
];

/// Limits that are one whole number.
const GL_LIMITS: &[(&str, GLenum)] = &[
    ("MAX_TEXTURE_SIZE", 0x0D33),
    ("MAX_CUBE_MAP_TEXTURE_SIZE", 0x851C),
    ("MAX_RENDERBUFFER_SIZE", 0x84E8),
    ("MAX_VERTEX_ATTRIBS", 0x8869),
    ("MAX_VERTEX_UNIFORM_VECTORS", 0x8DFB),
    ("MAX_FRAGMENT_UNIFORM_VECTORS", 0x8DFD),
    ("MAX_VARYING_VECTORS", 0x8DFC),
    ("MAX_TEXTURE_IMAGE_UNITS", 0x8872),
    ("MAX_VERTEX_TEXTURE_IMAGE_UNITS", 0x8B4C),
    ("MAX_COMBINED_TEXTURE_IMAGE_UNITS", 0x8B4D),
    ("MAX_3D_TEXTURE_SIZE", 0x8073),
    ("MAX_ARRAY_TEXTURE_LAYERS", 0x88FF),
    ("MAX_DRAW_BUFFERS", 0x8824),
    ("MAX_COLOR_ATTACHMENTS", 0x8CDF),
    ("MAX_SAMPLES", 0x8D57),
    ("MAX_UNIFORM_BUFFER_BINDINGS", 0x8A2F),
    ("MAX_UNIFORM_BLOCK_SIZE", 0x8A30),
    ("MAX_VERTEX_UNIFORM_BLOCKS", 0x8A2B),
    ("MAX_FRAGMENT_UNIFORM_BLOCKS", 0x8A2D),
    ("MAX_COMBINED_UNIFORM_BLOCKS", 0x8A2E),
    ("MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS", 0x8C8A),
    ("MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS", 0x8C8B),
    ("MAX_ELEMENTS_VERTICES", 0x80E8),
    ("MAX_ELEMENTS_INDICES", 0x80E9),
    ("MAX_VERTEX_OUTPUT_COMPONENTS", 0x9122),
    ("MAX_FRAGMENT_INPUT_COMPONENTS", 0x9125),
    ("MIN_PROGRAM_TEXEL_OFFSET", 0x8904),
    ("MAX_PROGRAM_TEXEL_OFFSET", 0x8905),
    ("MAX_COMPUTE_WORK_GROUP_INVOCATIONS", 0x90EB),
    ("MAX_COMPUTE_SHARED_MEMORY_SIZE", 0x8262),
    ("MAX_COMPUTE_UNIFORM_BLOCKS", 0x91BB),
    ("MAX_COMPUTE_TEXTURE_IMAGE_UNITS", 0x91BC),
    ("MAX_COMPUTE_IMAGE_UNIFORMS", 0x91BD),
    ("MAX_COMPUTE_SHADER_STORAGE_BLOCKS", 0x90DB),
    ("MAX_COMPUTE_ATOMIC_COUNTERS", 0x8265),
    ("MAX_VERTEX_SHADER_STORAGE_BLOCKS", 0x90D6),
    ("MAX_FRAGMENT_SHADER_STORAGE_BLOCKS", 0x90DA),
    ("MAX_SHADER_STORAGE_BUFFER_BINDINGS", 0x90DD),
    ("MAX_SHADER_STORAGE_BLOCK_SIZE", 0x90DE),
    ("MAX_VERTEX_IMAGE_UNIFORMS", 0x90CA),
    ("MAX_FRAGMENT_IMAGE_UNIFORMS", 0x90CE),
    ("MAX_IMAGE_UNITS", 0x8F38),
    ("MAX_VERTEX_ATOMIC_COUNTERS", 0x92D2),
    ("MAX_FRAGMENT_ATOMIC_COUNTERS", 0x92D6),
    ("MAX_VERTEX_ATTRIB_BINDINGS", 0x82DA),
    ("MAX_VERTEX_ATTRIB_STRIDE", 0x82E5),
    ("MAX_SAMPLE_MASK_WORDS", 0x8E59),
    ("MAX_COLOR_TEXTURE_SAMPLES", 0x910E),
    ("MAX_DEPTH_TEXTURE_SAMPLES", 0x910F),
    ("MAX_INTEGER_SAMPLES", 0x9110),
    ("MAX_FRAMEBUFFER_WIDTH", 0x9315),
    ("MAX_FRAMEBUFFER_HEIGHT", 0x9316),
];

pub fn of_gl(ctx: &GlContext) -> DriverFeatures {
    let names = ctx.extensions.split_whitespace().chain(ctx.egl_extensions.split_whitespace());
    let mut out = DriverFeatures { extensions: names.map(String::from).collect(), ..DriverFeatures::default() };
    out.extensions.sort();
    out.extensions.dedup();
    let gl = &ctx.gl;
    // Whether the last commands made no error. A driver without a context would never run out of them.
    let fine = || unsafe { (0..8).take_while(|_| (gl.get_error)() != GL_NO_ERROR).count() == 0 };
    fine();
    for &(name, limit) in GL_LIMITS {
        let mut value = 0;
        unsafe { (gl.get_integerv)(limit, &mut value) };
        if fine() {
            out.limits.insert(name.into(), value.into());
        }
    }
    if ctx.egl_version != (0, 0) {
        out.limits.insert("EGL_MINOR_VERSION".into(), ctx.egl_version.1.into());
    }
    if !ctx.dialect.is_es2() {
        out.formats = gl_formats(gl, &fine);
    }
    out
}

/// Makes a small texture in each format, draws to it, and asks for four samples.
fn gl_formats(gl: &GlFns, fine: &dyn Fn() -> bool) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let (Some(storage), Some(multisampled)) = (gl.tex_storage_2d, gl.renderbuffer_storage_multisample) else {
        return out;
    };
    for &(name, format) in GL_FORMATS {
        let mut uses = String::new();
        let (attachment, letter) = match name {
            "STENCIL_INDEX8" => (GL_STENCIL_ATTACHMENT, 'd'),
            n if n.starts_with("DEPTH") => (GL_DEPTH_ATTACHMENT, 'd'),
            _ => (GL_COLOR_ATTACHMENT0, 'c'),
        };
        let (mut tex, mut fbo, mut samples) = (0, 0, 0);
        unsafe {
            (gl.gen_textures)(1, &mut tex);
            (gl.bind_texture)(GL_TEXTURE_2D, tex);
            storage(GL_TEXTURE_2D, 1, format, 16, 16);
            let sampled = fine();
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            if sampled {
                uses.push('s');
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, tex, 0);
                if (gl.check_framebuffer_status)(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE && fine() {
                    uses.push(letter);
                }
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, 0, 0);
            }
            if !name.starts_with("COMPRESSED") {
                (gl.gen_renderbuffers)(1, &mut samples);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, samples);
                multisampled(GL_RENDERBUFFER, 4, format, 16, 16);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER, samples);
                if fine() && (gl.check_framebuffer_status)(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE {
                    uses.push('m');
                }
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, 0);
                (gl.delete_renderbuffers)(1, &samples);
            }
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            (gl.delete_framebuffers)(1, &fbo);
            (gl.bind_texture)(GL_TEXTURE_2D, 0);
            (gl.delete_textures)(1, &tex);
        }
        fine();
        if !uses.is_empty() {
            out.insert(name.into(), uses);
        }
    }
    out
}

// ---- Vulkan ----

/// The features of `VkPhysicalDeviceFeatures`, in its order.
pub(super) const OPTIONAL: [&str; 55] = [
    "robustBufferAccess",
    "fullDrawIndexUint32",
    "imageCubeArray",
    "independentBlend",
    "geometryShader",
    "tessellationShader",
    "sampleRateShading",
    "dualSrcBlend",
    "logicOp",
    "multiDrawIndirect",
    "drawIndirectFirstInstance",
    "depthClamp",
    "depthBiasClamp",
    "fillModeNonSolid",
    "depthBounds",
    "wideLines",
    "largePoints",
    "alphaToOne",
    "multiViewport",
    "samplerAnisotropy",
    "textureCompressionETC2",
    "textureCompressionASTC_LDR",
    "textureCompressionBC",
    "occlusionQueryPrecise",
    "pipelineStatisticsQuery",
    "vertexPipelineStoresAndAtomics",
    "fragmentStoresAndAtomics",
    "shaderTessellationAndGeometryPointSize",
    "shaderImageGatherExtended",
    "shaderStorageImageExtendedFormats",
    "shaderStorageImageMultisample",
    "shaderStorageImageReadWithoutFormat",
    "shaderStorageImageWriteWithoutFormat",
    "shaderUniformBufferArrayDynamicIndexing",
    "shaderSampledImageArrayDynamicIndexing",
    "shaderStorageBufferArrayDynamicIndexing",
    "shaderStorageImageArrayDynamicIndexing",
    "shaderClipDistance",
    "shaderCullDistance",
    "shaderFloat64",
    "shaderInt64",
    "shaderInt16",
    "shaderResourceResidency",
    "shaderResourceMinLod",
    "sparseBinding",
    "sparseResidencyBuffer",
    "sparseResidencyImage2D",
    "sparseResidencyImage3D",
    "sparseResidency2Samples",
    "sparseResidency4Samples",
    "sparseResidency8Samples",
    "sparseResidency16Samples",
    "sparseResidencyAliased",
    "variableMultisampleRate",
    "inheritedQueries",
];

/// All formats of Vulkan 1.0. The first one has the number 1.
const FORMATS: [&str; 184] = [
    "R4G4_UNORM_PACK8",
    "R4G4B4A4_UNORM_PACK16",
    "B4G4R4A4_UNORM_PACK16",
    "R5G6B5_UNORM_PACK16",
    "B5G6R5_UNORM_PACK16",
    "R5G5B5A1_UNORM_PACK16",
    "B5G5R5A1_UNORM_PACK16",
    "A1R5G5B5_UNORM_PACK16",
    "R8_UNORM",
    "R8_SNORM",
    "R8_USCALED",
    "R8_SSCALED",
    "R8_UINT",
    "R8_SINT",
    "R8_SRGB",
    "R8G8_UNORM",
    "R8G8_SNORM",
    "R8G8_USCALED",
    "R8G8_SSCALED",
    "R8G8_UINT",
    "R8G8_SINT",
    "R8G8_SRGB",
    "R8G8B8_UNORM",
    "R8G8B8_SNORM",
    "R8G8B8_USCALED",
    "R8G8B8_SSCALED",
    "R8G8B8_UINT",
    "R8G8B8_SINT",
    "R8G8B8_SRGB",
    "B8G8R8_UNORM",
    "B8G8R8_SNORM",
    "B8G8R8_USCALED",
    "B8G8R8_SSCALED",
    "B8G8R8_UINT",
    "B8G8R8_SINT",
    "B8G8R8_SRGB",
    "R8G8B8A8_UNORM",
    "R8G8B8A8_SNORM",
    "R8G8B8A8_USCALED",
    "R8G8B8A8_SSCALED",
    "R8G8B8A8_UINT",
    "R8G8B8A8_SINT",
    "R8G8B8A8_SRGB",
    "B8G8R8A8_UNORM",
    "B8G8R8A8_SNORM",
    "B8G8R8A8_USCALED",
    "B8G8R8A8_SSCALED",
    "B8G8R8A8_UINT",
    "B8G8R8A8_SINT",
    "B8G8R8A8_SRGB",
    "A8B8G8R8_UNORM_PACK32",
    "A8B8G8R8_SNORM_PACK32",
    "A8B8G8R8_USCALED_PACK32",
    "A8B8G8R8_SSCALED_PACK32",
    "A8B8G8R8_UINT_PACK32",
    "A8B8G8R8_SINT_PACK32",
    "A8B8G8R8_SRGB_PACK32",
    "A2R10G10B10_UNORM_PACK32",
    "A2R10G10B10_SNORM_PACK32",
    "A2R10G10B10_USCALED_PACK32",
    "A2R10G10B10_SSCALED_PACK32",
    "A2R10G10B10_UINT_PACK32",
    "A2R10G10B10_SINT_PACK32",
    "A2B10G10R10_UNORM_PACK32",
    "A2B10G10R10_SNORM_PACK32",
    "A2B10G10R10_USCALED_PACK32",
    "A2B10G10R10_SSCALED_PACK32",
    "A2B10G10R10_UINT_PACK32",
    "A2B10G10R10_SINT_PACK32",
    "R16_UNORM",
    "R16_SNORM",
    "R16_USCALED",
    "R16_SSCALED",
    "R16_UINT",
    "R16_SINT",
    "R16_SFLOAT",
    "R16G16_UNORM",
    "R16G16_SNORM",
    "R16G16_USCALED",
    "R16G16_SSCALED",
    "R16G16_UINT",
    "R16G16_SINT",
    "R16G16_SFLOAT",
    "R16G16B16_UNORM",
    "R16G16B16_SNORM",
    "R16G16B16_USCALED",
    "R16G16B16_SSCALED",
    "R16G16B16_UINT",
    "R16G16B16_SINT",
    "R16G16B16_SFLOAT",
    "R16G16B16A16_UNORM",
    "R16G16B16A16_SNORM",
    "R16G16B16A16_USCALED",
    "R16G16B16A16_SSCALED",
    "R16G16B16A16_UINT",
    "R16G16B16A16_SINT",
    "R16G16B16A16_SFLOAT",
    "R32_UINT",
    "R32_SINT",
    "R32_SFLOAT",
    "R32G32_UINT",
    "R32G32_SINT",
    "R32G32_SFLOAT",
    "R32G32B32_UINT",
    "R32G32B32_SINT",
    "R32G32B32_SFLOAT",
    "R32G32B32A32_UINT",
    "R32G32B32A32_SINT",
    "R32G32B32A32_SFLOAT",
    "R64_UINT",
    "R64_SINT",
    "R64_SFLOAT",
    "R64G64_UINT",
    "R64G64_SINT",
    "R64G64_SFLOAT",
    "R64G64B64_UINT",
    "R64G64B64_SINT",
    "R64G64B64_SFLOAT",
    "R64G64B64A64_UINT",
    "R64G64B64A64_SINT",
    "R64G64B64A64_SFLOAT",
    "B10G11R11_UFLOAT_PACK32",
    "E5B9G9R9_UFLOAT_PACK32",
    "D16_UNORM",
    "X8_D24_UNORM_PACK32",
    "D32_SFLOAT",
    "S8_UINT",
    "D16_UNORM_S8_UINT",
    "D24_UNORM_S8_UINT",
    "D32_SFLOAT_S8_UINT",
    "BC1_RGB_UNORM_BLOCK",
    "BC1_RGB_SRGB_BLOCK",
    "BC1_RGBA_UNORM_BLOCK",
    "BC1_RGBA_SRGB_BLOCK",
    "BC2_UNORM_BLOCK",
    "BC2_SRGB_BLOCK",
    "BC3_UNORM_BLOCK",
    "BC3_SRGB_BLOCK",
    "BC4_UNORM_BLOCK",
    "BC4_SNORM_BLOCK",
    "BC5_UNORM_BLOCK",
    "BC5_SNORM_BLOCK",
    "BC6H_UFLOAT_BLOCK",
    "BC6H_SFLOAT_BLOCK",
    "BC7_UNORM_BLOCK",
    "BC7_SRGB_BLOCK",
    "ETC2_R8G8B8_UNORM_BLOCK",
    "ETC2_R8G8B8_SRGB_BLOCK",
    "ETC2_R8G8B8A1_UNORM_BLOCK",
    "ETC2_R8G8B8A1_SRGB_BLOCK",
    "ETC2_R8G8B8A8_UNORM_BLOCK",
    "ETC2_R8G8B8A8_SRGB_BLOCK",
    "EAC_R11_UNORM_BLOCK",
    "EAC_R11_SNORM_BLOCK",
    "EAC_R11G11_UNORM_BLOCK",
    "EAC_R11G11_SNORM_BLOCK",
    "ASTC_4x4_UNORM_BLOCK",
    "ASTC_4x4_SRGB_BLOCK",
    "ASTC_5x4_UNORM_BLOCK",
    "ASTC_5x4_SRGB_BLOCK",
    "ASTC_5x5_UNORM_BLOCK",
    "ASTC_5x5_SRGB_BLOCK",
    "ASTC_6x5_UNORM_BLOCK",
    "ASTC_6x5_SRGB_BLOCK",
    "ASTC_6x6_UNORM_BLOCK",
    "ASTC_6x6_SRGB_BLOCK",
    "ASTC_8x5_UNORM_BLOCK",
    "ASTC_8x5_SRGB_BLOCK",
    "ASTC_8x6_UNORM_BLOCK",
    "ASTC_8x6_SRGB_BLOCK",
    "ASTC_8x8_UNORM_BLOCK",
    "ASTC_8x8_SRGB_BLOCK",
    "ASTC_10x5_UNORM_BLOCK",
    "ASTC_10x5_SRGB_BLOCK",
    "ASTC_10x6_UNORM_BLOCK",
    "ASTC_10x6_SRGB_BLOCK",
    "ASTC_10x8_UNORM_BLOCK",
    "ASTC_10x8_SRGB_BLOCK",
    "ASTC_10x10_UNORM_BLOCK",
    "ASTC_10x10_SRGB_BLOCK",
    "ASTC_12x10_UNORM_BLOCK",
    "ASTC_12x10_SRGB_BLOCK",
    "ASTC_12x12_UNORM_BLOCK",
    "ASTC_12x12_SRGB_BLOCK",
];

/// Flags of `VkFormatProperties` for images and for buffers, and their letters in `features::USES`.
const IMAGE_USES: [(VkFlags, char); 9] = [
    (0x1, 's'),
    (0x1000, 'l'),
    (0x2, 'i'),
    (0x4, 'a'),
    (0x80, 'c'),
    (0x100, 'b'),
    (0x200, 'd'),
    (0x400, 'r'),
    (0x800, 'w'),
];
const BUFFER_USES: [(VkFlags, char); 3] = [(0x8, 't'), (0x10, 'u'), (0x40, 'v')];

/// Whole numbers in `VkPhysicalDeviceLimits`: the name, where it starts, and how many bytes it has.
const LIMITS: &[(&str, usize, usize)] = &[
    ("maxImageDimension1D", 0, 4),
    ("maxImageDimension2D", 4, 4),
    ("maxImageDimension3D", 8, 4),
    ("maxImageDimensionCube", 12, 4),
    ("maxImageArrayLayers", 16, 4),
    ("maxTexelBufferElements", 20, 4),
    ("maxUniformBufferRange", 24, 4),
    ("maxStorageBufferRange", 28, 4),
    ("maxPushConstantsSize", 32, 4),
    ("maxMemoryAllocationCount", 36, 4),
    ("maxSamplerAllocationCount", 40, 4),
    ("bufferImageGranularity", 48, 8),
    ("sparseAddressSpaceSize", 56, 8),
    ("maxBoundDescriptorSets", 64, 4),
    ("maxPerStageDescriptorSamplers", 68, 4),
    ("maxPerStageDescriptorUniformBuffers", 72, 4),
    ("maxPerStageDescriptorStorageBuffers", 76, 4),
    ("maxPerStageDescriptorSampledImages", 80, 4),
    ("maxPerStageDescriptorStorageImages", 84, 4),
    ("maxPerStageDescriptorInputAttachments", 88, 4),
    ("maxPerStageResources", 92, 4),
    ("maxDescriptorSetSamplers", 96, 4),
    ("maxDescriptorSetUniformBuffers", 100, 4),
    ("maxDescriptorSetUniformBuffersDynamic", 104, 4),
    ("maxDescriptorSetStorageBuffers", 108, 4),
    ("maxDescriptorSetStorageBuffersDynamic", 112, 4),
    ("maxDescriptorSetSampledImages", 116, 4),
    ("maxDescriptorSetStorageImages", 120, 4),
    ("maxDescriptorSetInputAttachments", 124, 4),
    ("maxVertexInputAttributes", 128, 4),
    ("maxVertexInputBindings", 132, 4),
    ("maxVertexInputAttributeOffset", 136, 4),
    ("maxVertexInputBindingStride", 140, 4),
    ("maxVertexOutputComponents", 144, 4),
    ("maxTessellationGenerationLevel", 148, 4),
    ("maxTessellationPatchSize", 152, 4),
    ("maxTessellationControlPerVertexInputComponents", 156, 4),
    ("maxTessellationControlPerVertexOutputComponents", 160, 4),
    ("maxTessellationControlPerPatchOutputComponents", 164, 4),
    ("maxTessellationControlTotalOutputComponents", 168, 4),
    ("maxTessellationEvaluationInputComponents", 172, 4),
    ("maxTessellationEvaluationOutputComponents", 176, 4),
    ("maxGeometryShaderInvocations", 180, 4),
    ("maxGeometryInputComponents", 184, 4),
    ("maxGeometryOutputComponents", 188, 4),
    ("maxGeometryOutputVertices", 192, 4),
    ("maxGeometryTotalOutputComponents", 196, 4),
    ("maxFragmentInputComponents", 200, 4),
    ("maxFragmentOutputAttachments", 204, 4),
    ("maxFragmentDualSrcAttachments", 208, 4),
    ("maxFragmentCombinedOutputResources", 212, 4),
    ("maxComputeSharedMemorySize", 216, 4),
    ("maxComputeWorkGroupCountX", 220, 4),
    ("maxComputeWorkGroupCountY", 224, 4),
    ("maxComputeWorkGroupCountZ", 228, 4),
    ("maxComputeWorkGroupInvocations", 232, 4),
    ("maxComputeWorkGroupSizeX", 236, 4),
    ("maxComputeWorkGroupSizeY", 240, 4),
    ("maxComputeWorkGroupSizeZ", 244, 4),
    ("subPixelPrecisionBits", 248, 4),
    ("subTexelPrecisionBits", 252, 4),
    ("mipmapPrecisionBits", 256, 4),
    ("maxDrawIndexedIndexValue", 260, 4),
    ("maxDrawIndirectCount", 264, 4),
    ("maxViewports", 276, 4),
    ("maxViewportDimensionsX", 280, 4),
    ("maxViewportDimensionsY", 284, 4),
    ("viewportSubPixelBits", 296, 4),
    ("minTexelBufferOffsetAlignment", 312, 8),
    ("minUniformBufferOffsetAlignment", 320, 8),
    ("minStorageBufferOffsetAlignment", 328, 8),
    ("minTexelOffset", 336, 4),
    ("maxTexelOffset", 340, 4),
    ("minTexelGatherOffset", 344, 4),
    ("maxTexelGatherOffset", 348, 4),
    ("subPixelInterpolationOffsetBits", 360, 4),
    ("maxFramebufferWidth", 364, 4),
    ("maxFramebufferHeight", 368, 4),
    ("maxFramebufferLayers", 372, 4),
    ("framebufferColorSampleCounts", 376, 4),
    ("framebufferDepthSampleCounts", 380, 4),
    ("framebufferStencilSampleCounts", 384, 4),
    ("framebufferNoAttachmentsSampleCounts", 388, 4),
    ("maxColorAttachments", 392, 4),
    ("sampledImageColorSampleCounts", 396, 4),
    ("sampledImageIntegerSampleCounts", 400, 4),
    ("sampledImageDepthSampleCounts", 404, 4),
    ("sampledImageStencilSampleCounts", 408, 4),
    ("storageImageSampleCounts", 412, 4),
    ("maxSampleMaskWords", 416, 4),
    ("timestampComputeAndGraphics", 420, 4),
    ("maxClipDistances", 428, 4),
    ("maxCullDistances", 432, 4),
    ("maxCombinedClipAndCullDistances", 436, 4),
    ("discreteQueuePriorities", 440, 4),
    ("strictLines", 468, 4),
    ("standardSampleLocations", 472, 4),
    ("optimalBufferCopyOffsetAlignment", 480, 8),
    ("optimalBufferCopyRowPitchAlignment", 488, 8),
    ("nonCoherentAtomSize", 496, 8),
];

pub fn of_vulkan(ctx: &VkContext, c: &Commands) -> DriverFeatures {
    let gpu = ctx.physical;
    let mut extensions: Vec<String> = Vec::new();
    // First how many there are, then all of them: of the instance and of the device.
    for device in [false, true] {
        let list = |count: &mut u32, to| match device {
            true => vk!(c, vkEnumerateDeviceExtensionProperties(gpu, null(), count, to)),
            false => vk!(c, vkEnumerateInstanceExtensionProperties(null(), count, to)),
        };
        let mut count = 0;
        list(&mut count, std::ptr::null_mut());
        let mut all = vec![VkExtensionProperties { extensionName: [0; 256], specVersion: 0 }; count as usize];
        list(&mut count, all.as_mut_ptr());
        all.truncate(count as usize);
        let name = |e: &VkExtensionProperties| unsafe { CStr::from_ptr(e.extensionName.as_ptr()) };
        extensions.extend(all.iter().map(|e| name(e).to_string_lossy().into_owned()));
    }
    extensions.sort();
    extensions.dedup();

    let mut has = VkPhysicalDeviceFeatures::default();
    vk!(c, vkGetPhysicalDeviceFeatures(gpu, &mut has));
    let optional = OPTIONAL.iter().zip(has.raw).filter(|f| f.1 != 0).map(|f| f.0.to_string()).collect();

    let mut formats = BTreeMap::new();
    for (name, format) in FORMATS.iter().zip(1..) {
        let mut can = VkFormatProperties { linearTilingFeatures: 0, optimalTilingFeatures: 0, bufferFeatures: 0 };
        vk!(c, vkGetPhysicalDeviceFormatProperties(gpu, format, &mut can));
        let image = IMAGE_USES.iter().filter(|u| can.optimalTilingFeatures & u.0 != 0);
        let buffer = BUFFER_USES.iter().filter(|u| can.bufferFeatures & u.0 != 0);
        let uses: String = image.chain(buffer).map(|u| u.1).collect();
        if !uses.is_empty() {
            formats.insert(name.to_string(), uses);
        }
    }

    let mut limits = BTreeMap::new();
    let mut about = unsafe { std::mem::zeroed::<VkPhysicalDeviceProperties>() };
    vk!(c, vkGetPhysicalDeviceProperties(gpu, &mut about));
    for &(name, at, size) in LIMITS {
        let bytes = &about.limits[at..at + size];
        let value = match size {
            8 => i64::try_from(u64::from_ne_bytes(bytes.try_into().unwrap())).unwrap_or(i64::MAX),
            _ if name.starts_with("minTexel") && name.ends_with("Offset") => {
                i32::from_ne_bytes(bytes.try_into().unwrap()).into()
            }
            _ => u32::from_ne_bytes(bytes.try_into().unwrap()).into(),
        };
        limits.insert(name.to_string(), value);
    }
    DriverFeatures { extensions, optional, formats, limits }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::USES;

    #[test]
    fn the_lists_follow_the_order_of_the_headers() {
        let feature = |name: &str| OPTIONAL.iter().position(|f| *f == name);
        assert_eq!(feature("depthBounds"), Some(VK_FEATURE_DEPTH_BOUNDS));
        assert_eq!(feature("largePoints"), Some(VK_FEATURE_LARGE_POINTS));
        assert_eq!(feature("textureCompressionETC2"), Some(20));
        for format in [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D16_UNORM, VK_FORMAT_B10G11R11_UFLOAT_PACK32] {
            assert_eq!(FORMATS[format as usize - 1], vk_format_name(format));
        }
        let limit = |name: &str| LIMITS.iter().find(|l| l.0 == name).map(|l| l.1);
        assert_eq!(limit("maxComputeSharedMemorySize"), Some(VK_LIMIT_MAX_COMPUTE_SHARED_MEMORY));
        assert_eq!(limit("framebufferDepthSampleCounts"), Some(VK_LIMIT_FRAMEBUFFER_DEPTH_SAMPLE_COUNTS));
        for (_, letter) in IMAGE_USES.iter().chain(&BUFFER_USES) {
            assert!(USES.iter().any(|u| u.0 == *letter), "{letter}");
        }
    }
}
