//! Extensions of EGL, and those of OpenGL ES that only work together with it:
//! images that several textures share, fences, and special contexts.

use super::*;
use crate::backend::outside::{self, system_memory, Exported, Object};
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

pub(super) const CHECKS: &[Check] = &[
    ("GL_OES_EGL_image", 20, shared_texture),
    ("GL_OES_EGL_image_external", 20, |r| external(r, 100)),
    ("GL_OES_EGL_image_external_essl3", 30, |r| external(r, 300)),
    ("GL_EXT_EGL_image_storage", 30, |r| shared_storage(r, &[&[]])),
    // GL_SURFACE_COMPRESSION_EXT: with GL_SURFACE_COMPRESSION_FIXED_RATE_NONE_EXT, and with the default
    ("GL_EXT_EGL_image_storage_compression", 30, |r| shared_storage(r, &[&[0x96C0, 0x96C1, 0], &[0x96C0, 0x96C2, 0]])),
    ("GL_OES_EGL_sync", 20, fence),
    ("GL_KHR_no_error", 20, without_errors),
    ("GL_KHR_robust_buffer_access_behavior", 31, robust_reads),
    ("EGL_KHR_image_base", 20, shared_texture),
    ("EGL_KHR_gl_texture_2D_image", 20, image_of_a_level),
    ("EGL_KHR_gl_texture_cubemap_image", 20, image_of_a_face),
    ("EGL_KHR_gl_texture_3D_image", 20, image_of_a_slice),
    ("EGL_KHR_gl_renderbuffer_image", 20, image_of_a_renderbuffer),
    ("EGL_MESA_image_dma_buf_export", 20, exported),
    ("EGL_EXT_image_dma_buf_import", 20, |r| imported(r, false)),
    ("EGL_EXT_image_dma_buf_import_modifiers", 20, |r| imported(r, true)),
    ("EGL_KHR_fence_sync", 20, fence),
    ("EGL_KHR_wait_sync", 20, fence_for_the_gpu),
    ("EGL_KHR_reusable_sync", 20, set_by_hand),
    ("EGL_ANDROID_native_fence_sync", 20, fence_as_a_file),
    ("EGL_KHR_surfaceless_context", 20, without_surface),
    ("EGL_KHR_create_context", 20, chosen_version),
    ("EGL_KHR_create_context_no_error", 20, without_errors),
    ("EGL_EXT_create_context_robustness", 20, robust),
    ("EGL_KHR_no_config_context", 20, without_config),
    ("EGL_MESA_configless_context", 20, without_config),
    ("EGL_IMG_context_priority", 20, priority),
    ("EGL_KHR_context_flush_control", 20, no_flush),
    ("EGL_KHR_gl_colorspace", 30, srgb_surface),
    ("EGL_EXT_pixel_format_float", 20, kind_of_colors),
    ("EGL_ANDROID_blob_cache", 20, cache_of_the_program),
    ("EGL_KHR_debug", 20, messages),
    ("EGL_MESA_query_driver", 20, driver_name),
    ("EGL_KHR_get_all_proc_addresses", 20, all_addresses),
    ("EGL_KHR_client_get_all_proc_addresses", 20, all_addresses),
    ("EGL_KHR_config_attribs", 20, conformant),
    ("EGL_EXT_config_select_group", 20, groups),
    ("EGL_EXT_surface_compression", 20, rates),
    ("EGL_EXT_client_extensions", 20, without_a_display),
    ("EGL_EXT_device_base", 20, devices),
    ("EGL_EXT_device_enumeration", 20, devices),
    ("EGL_EXT_device_query", 20, devices),
    ("EGL_EXT_explicit_device", 20, chosen_device),
    ("EGL_EXT_platform_base", 20, some_display),
    ("EGL_EXT_platform_device", 20, display_of_a_device),
    ("EGL_MESA_platform_surfaceless", 20, |r| display(r, SURFACELESS, std::ptr::null_mut())),
    ("EGL_KHR_platform_gbm", 20, |r| display(r, GBM, outside::buffer_manager()?)),
    ("EGL_MESA_platform_gbm", 20, |r| display(r, GBM, outside::buffer_manager()?)),
    ("EGL_KHR_platform_wayland", 20, |r| display(r, 0x31D8, outside::compositor()?)),
    ("EGL_EXT_platform_wayland", 20, |r| display(r, 0x31D8, outside::compositor()?)),
    ("EGL_KHR_platform_x11", 20, |r| display(r, 0x31D5, outside::x_server()?)),
    ("EGL_EXT_platform_x11", 20, |r| display(r, 0x31D5, outside::x_server()?)),
    ("EGL_EXT_platform_xcb", 20, |r| display(r, 0x31DC, outside::x_connection()?)),
    ("EGL_MESA_x11_native_visual_id", 20, |_| {
        outside::x_server()?;
        unknown("it takes a window to see it")
    }),
    ("EGL_KHR_partial_update", 20, |_| unknown("it takes a window to see it")),
    ("EGL_KHR_cl_event2", 20, |_| unknown("it takes OpenCL to see it")),
    ("EGL_MESA_gl_interop", 20, |_| unknown("it takes OpenCL to see it")),
];

const SURFACELESS: u32 = 0x31DD;
const GBM: u32 = 0x31D7;
const DEVICE: u32 = 0x313F;

type Handle = Object;
type Attributes = *const i32;

const NONE: i32 = 0x3038;
const TEXTURE_2D: u32 = 0x30B1;

/// The address of a command of EGL, whose name is given in full.
macro_rules! egl {
    ($r:expr, $name:literal, ($($arg:ty),* $(,)?) $(-> $ret:ty)?) => {{
        let p = $r.ctx.egl().address($name);
        if p.is_null() {
            return Err(format!("{} is missing", $name.to_string_lossy()));
        }
        unsafe { std::mem::transmute::<*const c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(p) }
    }};
}

/// Makes an image of something, and tells the error if there is none.
fn image(r: &Rig, context: Handle, target: u32, what: usize, attributes: &[i32]) -> Result<Handle, String> {
    let create = egl!(r, c"eglCreateImageKHR", (Handle, Handle, u32, Handle, Attributes) -> Handle);
    let error = egl!(r, c"eglGetError", () -> i32);
    let attributes = [attributes, &[NONE]].concat();
    unsafe {
        error();
        let image = create(r.ctx.egl().display, context, target, what as Handle, attributes.as_ptr());
        if image.is_null() {
            Err(format!("no image (EGL error 0x{:x})", error()))
        } else {
            Ok(image)
        }
    }
}

/// Another texture with the same contents as an image. It stays bound.
fn texture_of(r: &Rig, target: GLenum, image: Handle) -> Result<GLuint, String> {
    let p = (r.ctx.load)(c"glEGLImageTargetTexture2DOES");
    so(!p.is_null(), || "glEGLImageTargetTexture2DOES is missing".into())?;
    let fill: unsafe extern "system" fn(GLenum, Handle) = unsafe { std::mem::transmute(p) };
    let t = r.bare(target);
    unsafe { fill(target, image) };
    Ok(t)
}

/// A green texture of the size of the picture, and an image of it. If a driver
/// makes no images of textures, it gets memory of the system.
fn green_image(r: &Rig) -> Result<(GLuint, Handle), String> {
    let t = r.texture(SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, &[GREEN; (SIZE * SIZE) as usize]);
    match image(r, r.ctx.egl().context, TEXTURE_2D, t as usize, &[]) {
        Ok(image) => Ok((t, image)),
        Err(e) if r.offers("EGL_KHR_gl_texture_2D_image") => Err(e),
        Err(_) => {
            let memory = system_memory()?;
            let image = import(r, &memory, false).or_else(|_| import(r, &memory, true));
            unsafe { libc::close(memory.fd) };
            let image = image?;
            Ok((texture_of(r, GL_TEXTURE_2D, image)?, image))
        }
    }
}

/// What is drawn into the second texture shows up in the first one.
fn shared_texture(r: &Rig) -> Outcome {
    let destroy = egl!(r, c"eglDestroyImageKHR", (Handle, Handle) -> u32);
    let (first, image) = green_image(r)?;
    let second = texture_of(r, GL_TEXTURE_2D, image)?;
    so(unsafe { destroy(r.ctx.egl().display, image) } == 1, || "the image cannot be destroyed".into())?;
    same(r.texel(0.5, 0.5)?, GREEN)?;
    r.framebuffer(second);
    r.complete()?;
    r.clear(BLUE_F);
    unsafe {
        (r.gl.finish)();
        (r.gl.bind_texture)(GL_TEXTURE_2D, first);
    }
    same(r.texel(0.5, 0.5)?, BLUE)
}

/// An image is green. A driver may refuse to make a texture of it, if it can
/// still make a renderbuffer.
fn shows_green(r: &Rig, image: Handle) -> Outcome {
    texture_of(r, GL_TEXTURE_2D, image)?;
    if r.error() == GL_NO_ERROR {
        return same(r.texel(0.5, 0.5)?, GREEN);
    }
    let p = (r.ctx.load)(c"glEGLImageTargetRenderbufferStorageOES");
    so(!p.is_null(), || "glEGLImageTargetRenderbufferStorageOES is missing".into())?;
    let fill: unsafe extern "system" fn(GLenum, Handle) = unsafe { std::mem::transmute(p) };
    r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, GL_RGBA8);
    unsafe { fill(GL_RENDERBUFFER, image) };
    r.complete()?;
    same(r.pixel(8, 8), GREEN)
}

fn external(r: &Rig, version: u32) -> Outcome {
    let (_, image) = green_image(r)?;
    let target = 0x8D65;
    texture_of(r, target, image)?;
    let read = if version == 100 { "texture2D" } else { "texture" };
    let prog =
        r.filling(version, &r.on(), "uniform mediump samplerExternalOES s;", &format!("color = {read}(s, uv);"))?;
    same(r.shown(prog), GREEN)
}

/// The storage of a texture, made from an image with each of these lists of attributes.
fn shared_storage(r: &Rig, lists: &[&[i32]]) -> Outcome {
    let fill = cmd!(r, "glEGLImageTargetTexStorage", (GLenum, Handle, Attributes));
    let (_, image) = green_image(r)?;
    for list in lists {
        r.bare(GL_TEXTURE_2D);
        unsafe { fill(GL_TEXTURE_2D, image, if list.is_empty() { std::ptr::null() } else { list.as_ptr() }) };
        same(r.texel(0.5, 0.5)?, GREEN)?;
    }
    Ok(())
}

fn image_of_a_level(r: &Rig) -> Outcome {
    let t = r.bare(GL_TEXTURE_2D);
    for (level, color) in [RED, GREEN, RED, RED, RED].into_iter().enumerate() {
        let (side, rgba) = (SIZE >> level, GL_RGBA);
        let (data, kind) = (vec![color; (side * side) as usize], GL_UNSIGNED_BYTE);
        let (level, data) = (level as GLint, data.as_ptr().cast());
        unsafe { (r.gl.tex_image_2d)(GL_TEXTURE_2D, level, rgba as GLint, side, side, 0, rgba, kind, data) };
    }
    shows_green(r, image(r, r.ctx.egl().context, TEXTURE_2D, t as usize, &[0x30BC, 1])?)
    // EGL_GL_TEXTURE_LEVEL
}

fn image_of_a_face(r: &Rig) -> Outcome {
    let t = r.bare(GL_TEXTURE_CUBE_MAP);
    for face in 0..6 {
        let data = [if face == 3 { GREEN } else { RED }; (SIZE * SIZE) as usize];
        let (face, rgba) = (GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, GL_RGBA);
        let (kind, data) = (GL_UNSIGNED_BYTE, data.as_ptr().cast());
        unsafe { (r.gl.tex_image_2d)(face, 0, rgba as GLint, SIZE, SIZE, 0, rgba, kind, data) };
    }
    // EGL_GL_TEXTURE_CUBE_MAP_NEGATIVE_Y
    shows_green(r, image(r, r.ctx.egl().context, 0x30B6, t as usize, &[])?)
}

fn image_of_a_slice(r: &Rig) -> Outcome {
    let p = (r.ctx.load)(if r.es >= 30 { c"glTexImage3D" } else { c"glTexImage3DOES" });
    so(!p.is_null(), || "glTexImage3D is missing".into())?;
    type Image3d = unsafe extern "system" fn(GLenum, i32, GLenum, i32, i32, i32, i32, GLenum, GLenum, *const c_void);
    let fill: Image3d = unsafe { std::mem::transmute(p) };
    let t = r.bare(GL_TEXTURE_3D);
    let layer = (SIZE * SIZE) as usize;
    let data = [vec![RED; layer], vec![GREEN; layer]].concat();
    unsafe { fill(GL_TEXTURE_3D, 0, GL_RGBA, SIZE, SIZE, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.as_ptr().cast()) };
    // EGL_GL_TEXTURE_3D, EGL_GL_TEXTURE_ZOFFSET
    shows_green(r, image(r, r.ctx.egl().context, 0x30B2, t as usize, &[0x30BD, 1])?)
}

fn image_of_a_renderbuffer(r: &Rig) -> Outcome {
    r.framebuffer(0);
    let rb = r.renderbuffer(GL_COLOR_ATTACHMENT0, GL_RGBA8);
    r.complete()?;
    r.clear(GREEN_F);
    unsafe { (r.gl.finish)() };
    shows_green(r, image(r, r.ctx.egl().context, 0x30B9, rb as usize, &[])?) // EGL_GL_RENDERBUFFER
}

// ---- Memory that other processes and devices can see ----

fn export(r: &Rig) -> Result<Exported, String> {
    let ask = egl!(r, c"eglExportDMABUFImageQueryMESA", (Handle, Handle, *mut i32, *mut i32, *mut u64) -> u32);
    let export = egl!(r, c"eglExportDMABUFImageMESA", (Handle, Handle, *mut i32, *mut i32, *mut i32) -> u32);
    let (_, image) = green_image(r)?;
    let (dpy, mut fourcc, mut planes, mut modifiers) = (r.ctx.egl().display, 0, 0, [0u64; 4]);
    let known = unsafe { ask(dpy, image, &mut fourcc, &mut planes, modifiers.as_mut_ptr()) };
    so(known == 1 && planes == 1, || format!("{planes} planes of 0x{fourcc:x}"))?;
    let (mut fds, mut strides, mut offsets) = ([-1; 4], [0; 4], [0; 4]);
    let done = unsafe { export(dpy, image, fds.as_mut_ptr(), strides.as_mut_ptr(), offsets.as_mut_ptr()) };
    so(done == 1 && fds[0] >= 0, || "no file for the image".into())?;
    Ok(Exported { fourcc, modifier: modifiers[0], fd: fds[0], stride: strides[0], offset: offsets[0] })
}

/// The file has room for the picture.
fn exported(r: &Rig) -> Outcome {
    let e = export(r)?;
    let size = unsafe { libc::lseek(e.fd, 0, libc::SEEK_END) };
    unsafe { libc::close(e.fd) };
    so(e.stride >= SIZE * 4 && size >= i64::from(SIZE * SIZE * 4), || format!("{size} bytes, {} for a row", e.stride))
}

/// Makes an image of memory.
fn import(r: &Rig, e: &Exported, with_modifier: bool) -> Result<Handle, String> {
    // EGL_WIDTH, EGL_HEIGHT, EGL_LINUX_DRM_FOURCC_EXT, and the first plane
    let mut attributes =
        vec![0x3057, SIZE, 0x3056, SIZE, 0x3271, e.fourcc, 0x3272, e.fd, 0x3273, e.offset, 0x3274, e.stride];
    let unknown = e.modifier == 0x00FF_FFFF_FFFF_FFFF;
    if with_modifier && !unknown {
        attributes.extend([0x3443, e.modifier as i32, 0x3444, (e.modifier >> 32) as i32]);
    }
    image(r, std::ptr::null_mut(), 0x3270, 0, &attributes) // EGL_LINUX_DMA_BUF_EXT
}

fn imported(r: &Rig, with_modifier: bool) -> Outcome {
    if with_modifier {
        let formats = egl!(r, c"eglQueryDmaBufFormatsEXT", (Handle, i32, *mut i32, *mut i32) -> u32);
        let (mut list, mut count) = ([0; 256], 0);
        let known = unsafe { formats(r.ctx.egl().display, 256, list.as_mut_ptr(), &mut count) };
        so(known == 1 && count > 0, || "no format for memory of others".into())?;
    }
    let textures = r.offers("EGL_MESA_image_dma_buf_export") && r.offers("EGL_KHR_gl_texture_2D_image");
    let e = if textures { export(r)? } else { system_memory()? };
    let image = import(r, &e, with_modifier);
    unsafe { libc::close(e.fd) };
    texture_of(r, GL_TEXTURE_2D, image?)?;
    same(r.texel(0.5, 0.5)?, GREEN)
}

// ---- Fences ----

const SATISFIED: i32 = 0x30F6;
const SECONDS: u64 = 1_000_000_000;

fn sync(r: &Rig, kind: u32) -> Result<Handle, String> {
    let create = egl!(r, c"eglCreateSyncKHR", (Handle, u32, Attributes) -> Handle);
    let sync = unsafe { create(r.ctx.egl().display, kind, std::ptr::null()) };
    if sync.is_null() {
        Err("no fence".into())
    } else {
        Ok(sync)
    }
}

fn wait(r: &Rig, sync: Handle, nanoseconds: u64) -> Result<i32, String> {
    let wait = egl!(r, c"eglClientWaitSyncKHR", (Handle, Handle, i32, u64) -> i32);
    Ok(unsafe { wait(r.ctx.egl().display, sync, 1, nanoseconds) })
}

fn fence(r: &Rig) -> Outcome {
    let about = egl!(r, c"eglGetSyncAttribKHR", (Handle, Handle, i32, *mut i32) -> u32);
    let destroy = egl!(r, c"eglDestroySyncKHR", (Handle, Handle) -> u32);
    r.paint(GREEN_F, 0.0)?;
    let sync = sync(r, 0x30F9)?;
    let (got, mut status) = (wait(r, sync, 3 * SECONDS)?, 0);
    so(got == SATISFIED, || format!("0x{got:x} after a wait for it"))?;
    unsafe {
        about(r.ctx.egl().display, sync, 0x30F1, &mut status);
        destroy(r.ctx.egl().display, sync);
    }
    so(status == 0x30F2, || format!("the status is 0x{status:x} after it, not EGL_SIGNALED"))
}

fn fence_for_the_gpu(r: &Rig) -> Outcome {
    let hold = egl!(r, c"eglWaitSyncKHR", (Handle, Handle, i32) -> i32);
    r.paint(RED_F, 0.0)?;
    let sync = sync(r, 0x30F9)?;
    let got = unsafe { hold(r.ctx.egl().display, sync, 0) };
    so(got == 1, || format!("the command answers {got}"))?;
    r.paint(GREEN_F, 0.0)?;
    same(r.pixel(8, 8), GREEN)
}

fn set_by_hand(r: &Rig) -> Outcome {
    let signal = egl!(r, c"eglSignalSyncKHR", (Handle, Handle, u32) -> u32);
    let (signaled, unsignaled, expired) = (0x30F2, 0x30F3, 0x30F5);
    let sync = sync(r, 0x30FA)?;
    let mut got = vec![wait(r, sync, 1000)?];
    for state in [signaled, unsignaled] {
        unsafe { signal(r.ctx.egl().display, sync, state) };
        got.push(wait(r, sync, 1000)?);
    }
    so(got == [expired, SATISFIED, expired], || format!("{got:x?} before it is set, after it, and after a reset"))
}

fn fence_as_a_file(r: &Rig) -> Outcome {
    let dup = egl!(r, c"eglDupNativeFenceFDANDROID", (Handle, Handle) -> i32);
    r.paint(GREEN_F, 0.0)?;
    let sync = sync(r, 0x3144)?;
    unsafe { (r.gl.flush)() };
    let fd = unsafe { dup(r.ctx.egl().display, sync) };
    so(fd >= 0, || "no file for the fence".into())?;
    let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    let ready = unsafe { libc::poll(&mut poll, 1, 3000) };
    unsafe { libc::close(fd) };
    so(ready == 1 && poll.revents & libc::POLLIN != 0, || "the file never says that the GPU is done".into())
}

// ---- Contexts ----

/// Another context with more attributes, which is the one that draws from now on.
fn context<'a>(r: &Rig<'a>, config: Handle, attributes: &[i32]) -> Result<Rig<'a>, String> {
    let create = egl!(r, c"eglCreateContext", (Handle, Handle, Handle, Attributes) -> Handle);
    let current = egl!(r, c"eglMakeCurrent", (Handle, Handle, Handle, Handle) -> u32);
    let error = egl!(r, c"eglGetError", () -> i32);
    let version = [0x3098, if r.es >= 30 { 3 } else { 2 }];
    let attributes = [&version, attributes, &[NONE]].concat();
    let (dpy, none) = (r.ctx.egl().display, std::ptr::null_mut());
    unsafe {
        error();
        let context = create(dpy, config, none, attributes.as_ptr());
        so(!context.is_null(), || format!("no context (EGL error 0x{:x})", error()))?;
        so(current(dpy, none, none, context) == 1, || format!("the context cannot be used (0x{:x})", error()))?;
    }
    // The process ends soon after the checks, so the context may stay.
    Rig::new(r.ctx, r.name, r.es)
}

/// The context that is in use draws a picture.
fn draws(r: &Rig) -> Outcome {
    r.paint(GREEN_F, 0.0)?;
    same(r.pixel(8, 8), GREEN)
}

fn without_surface(r: &Rig) -> Outcome {
    let now = egl!(r, c"eglGetCurrentSurface", (i32) -> Handle);
    let r = &context(r, r.ctx.egl().config, &[])?;
    so(unsafe { now(0x3059) }.is_null(), || "there is a surface".into())?;
    draws(r)
}

fn chosen_version(r: &Rig) -> Outcome {
    // EGL_CONTEXT_MINOR_VERSION_KHR, and EGL_CONTEXT_FLAGS_KHR with the one for debugging.
    let r = &context(r, r.ctx.egl().config, &[0x30FB, 0, 0x30FC, 1])?;
    let version = r.gl.string(GL_VERSION);
    let want = if r.es >= 30 { "OpenGL ES 3." } else { "OpenGL ES " };
    so(version.starts_with(want), || format!("the version is {version}"))?;
    draws(r)
}

/// Right calls work as always, and a wrong one raises nothing that has to be reported.
fn without_errors(r: &Rig) -> Outcome {
    so(r.offers("EGL_KHR_create_context_no_error"), || "EGL cannot make such a context".into())?;
    let r = &context(r, r.ctx.egl().config, &[0x31B3, 1])?;
    let has_flags = r.gl.string(GL_VERSION).contains("ES 3.2");
    let flags = if has_flags { r.int(0x821E) } else { 8 };
    so(flags & 8 != 0, || format!("the flags of the context are 0x{flags:x}"))?;
    draws(r)
}

const ROBUST: [i32; 4] = [0x30BF, 1, 0x3138, 0x31BF];

fn robust(r: &Rig) -> Outcome {
    let r = &context(r, r.ctx.egl().config, &ROBUST)?;
    let strategy = r.int(0x8256); // GL_RESET_NOTIFICATION_STRATEGY
    so(strategy == 0x8252, || format!("the strategy is 0x{strategy:x}, not GL_LOSE_CONTEXT_ON_RESET"))?;
    draws(r)
}

/// What lies behind a buffer stays hidden.
fn robust_reads(r: &Rig) -> Outcome {
    if !r.offers("EGL_EXT_create_context_robustness") {
        return unknown("EGL makes no robust contexts here");
    }
    let r = &context(r, r.ctx.egl().config, &ROBUST[..2])?;
    let base = r.gl.bind_buffer_base.ok_or("glBindBufferBase is missing")?;
    let b = r.buffer(GL_SHADER_STORAGE_BUFFER, &[7u32; 4]);
    unsafe { base(GL_SHADER_STORAGE_BUFFER, 0, b) };
    let dispatch = r.gl.dispatch_compute.ok_or("glDispatchCompute is missing")?;
    let barrier = r.gl.memory_barrier.ok_or("glMemoryBarrier is missing")?;
    let image = r.gl.bind_image_texture.ok_or("glBindImageTexture is missing")?;
    let store = r.gl.tex_storage_2d.ok_or("glTexStorage2D is missing")?;
    let t = r.bare(GL_TEXTURE_2D);
    let prog = r.gl.compile_compute_program(
        "#version 310 es\nlayout(local_size_x = 1) in;
layout(std430, binding = 0) readonly buffer B { uint v[]; }; layout(rgba8, binding = 0) writeonly uniform highp image2D i;
uniform int far;
void main() {
    bool right = v[3] == 7u;
    for (int n = 1; n < 64; n++) { uint x = v[far * n]; right = right && (x == 0u || x == 7u); }
    imageStore(i, ivec2(0), right ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0));
}",
    )?;
    unsafe {
        store(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
        image(0, t, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
        (r.gl.use_program)(prog);
        (r.gl.uniform1i)(r.gl.uloc(prog, c"far"), 1021);
        dispatch(1, 1, 1);
        barrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    same(r.texel(0.5, 0.5)?, GREEN)
}

fn without_config(r: &Rig) -> Outcome {
    draws(&context(r, std::ptr::null_mut(), &[])?)
}

fn priority(r: &Rig) -> Outcome {
    let about = egl!(r, c"eglQueryContext", (Handle, Handle, i32, *mut i32) -> u32);
    let now = egl!(r, c"eglGetCurrentContext", () -> Handle);
    let (level, low) = (0x3100, 0x3103);
    let r = &context(r, r.ctx.egl().config, &[level, low])?;
    let mut got = 0;
    unsafe { about(r.ctx.egl().display, now(), level, &mut got) };
    // The driver may choose another one of the three levels, or the one for real time.
    so((0x3101..=0x3103).contains(&got) || got == 0x3357, || format!("the priority is 0x{got:x}"))?;
    draws(r)
}

fn no_flush(r: &Rig) -> Outcome {
    let r = &context(r, r.ctx.egl().config, &[0x2097, 0])?;
    if r.offers("GL_KHR_context_flush_control") {
        let got = r.int(0x82FB);
        so(got == 0, || format!("the behavior is 0x{got:x}, not GL_NONE"))?;
    }
    draws(r)
}

// ---- Everything else ----

/// A surface that turns linear colors into sRGB.
fn srgb_surface(r: &Rig) -> Outcome {
    let choose = egl!(r, c"eglChooseConfig", (Handle, Attributes, *mut Handle, i32, *mut i32) -> u32);
    let surface = egl!(r, c"eglCreatePbufferSurface", (Handle, Handle, Attributes) -> Handle);
    let current = egl!(r, c"eglMakeCurrent", (Handle, Handle, Handle, Handle) -> u32);
    let error = egl!(r, c"eglGetError", () -> i32);
    let (dpy, none) = (r.ctx.egl().display, std::ptr::null_mut());
    // Eight bits for each color, EGL_PBUFFER_BIT and EGL_OPENGL_ES3_BIT
    let wanted = [0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, 0x3033, 1, 0x3040, 0x40, NONE];
    let (mut configs, mut count) = ([none; 64], 0);
    unsafe { choose(dpy, wanted.as_ptr(), configs.as_mut_ptr(), 64, &mut count) };
    let attributes = [0x3057, SIZE, 0x3056, SIZE, 0x309D, 0x3089, NONE];
    let found = configs[..count.clamp(0, 64) as usize].iter().find_map(|&config| {
        let s = unsafe { surface(dpy, config, attributes.as_ptr()) };
        (!s.is_null()).then_some((config, s))
    });
    let Some((config, s)) = found else {
        unsafe { error() };
        return unknown("no surface without a window can have these colors");
    };
    let r = &context(r, config, &[])?;
    let of_this_thread = egl!(r, c"eglGetCurrentContext", () -> Handle);
    let context = unsafe { of_this_thread() };
    so(unsafe { current(dpy, s, s, context) } == 1, || "the surface cannot be used".into())?;
    unsafe {
        (r.gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
        (r.gl.viewport)(0, 0, SIZE, SIZE);
    }
    r.paint([0.5, 1.0, 0.0, 1.0], 0.0)?;
    same(r.pixel(8, 8), [188, 255, 0, 255])
}

fn kind_of_colors(r: &Rig) -> Outcome {
    let about = egl!(r, c"eglGetConfigAttrib", (Handle, Handle, i32, *mut i32) -> u32);
    let choose = egl!(r, c"eglChooseConfig", (Handle, Attributes, *mut Handle, i32, *mut i32) -> u32);
    let (kind, fixed, float) = (0x3339, 0x333A, 0x333B);
    let (egl, mut got, mut count) = (r.ctx.egl(), 0, -1);
    unsafe { about(egl.display, egl.config, kind, &mut got) };
    so(got == fixed, || format!("the colors of this config are 0x{got:x}, not EGL_COLOR_COMPONENT_TYPE_FIXED_EXT"))?;
    let known = unsafe { choose(egl.display, [kind, float, NONE].as_ptr(), std::ptr::null_mut(), 0, &mut count) };
    so(known == 1 && count >= 0, || "nobody can ask for floats".into())
}

static STORED: AtomicU32 = AtomicU32::new(0);

extern "C" fn store_blob(_key: *const c_void, _key_size: isize, _value: *const c_void, _size: isize) {
    STORED.fetch_add(1, SeqCst);
}

extern "C" fn load_blob(_key: *const c_void, _key_size: isize, _value: *mut c_void, _size: isize) -> isize {
    0
}

/// The driver hands over what it has compiled.
fn cache_of_the_program(r: &Rig) -> Outcome {
    type Store = extern "C" fn(*const c_void, isize, *const c_void, isize);
    type Load = extern "C" fn(*const c_void, isize, *mut c_void, isize) -> isize;
    let set = egl!(r, c"eglSetBlobCacheFuncsANDROID", (Handle, Store, Load));
    unsafe { set(r.ctx.egl().display, store_blob, load_blob) };
    // Nobody has compiled this before.
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |t| t.subsec_nanos());
    let body = format!("color = vec4(0.0, 1.0, 0.0, 1.0) * (1.0 + {}.0e-12);", seed % 1_000_000);
    same(r.shown(r.filling(100, "", "", &body)?), GREEN)?;
    unsafe { (r.gl.finish)() };
    let start = std::time::Instant::now();
    while STORED.load(SeqCst) == 0 && start.elapsed().as_secs() < 2 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    so(STORED.load(SeqCst) > 0, || "nothing arrives".into())
}

static HEARD: AtomicU32 = AtomicU32::new(0);

extern "C" fn hear(
    error: u32,
    _command: *const c_char,
    _kind: i32,
    _thread: Handle,
    _object: Handle,
    _text: *const c_char,
) {
    HEARD.store(error, SeqCst);
}

/// A wrong call is reported to a function.
fn messages(r: &Rig) -> Outcome {
    type Callback = extern "C" fn(u32, *const c_char, i32, Handle, Handle, *const c_char);
    let control = egl!(r, c"eglDebugMessageControlKHR", (Option<Callback>, *const isize) -> i32);
    let about = egl!(r, c"eglGetConfigAttrib", (Handle, Handle, i32, *mut i32) -> u32);
    let error = egl!(r, c"eglGetError", () -> i32);
    let (egl, mut v) = (r.ctx.egl(), 0);
    unsafe {
        so(control(Some(hear), std::ptr::null()) == 0x3000, || "the function is refused".into())?;
        about(egl.display, egl.config, 0x7777, &mut v);
        control(None, std::ptr::null());
        error();
    }
    let heard = HEARD.load(SeqCst);
    so(heard == 0x3004, || format!("the function hears 0x{heard:x}, not EGL_BAD_ATTRIBUTE"))
}

fn driver_name(r: &Rig) -> Outcome {
    let name = egl!(r, c"eglGetDisplayDriverName", (Handle) -> *const c_char);
    let p = unsafe { name(r.ctx.egl().display) };
    so(!p.is_null() && unsafe { *p } != 0, || "no name".into())
}

fn all_addresses(r: &Rig) -> Outcome {
    let get = egl!(r, c"eglGetProcAddress", (*const c_char) -> *const c_void);
    for name in [c"glClear", c"glDrawArrays", c"eglInitialize", c"eglChooseConfig"] {
        so(!unsafe { get(name.as_ptr()) }.is_null(), || format!("no address for {}", name.to_string_lossy()))?;
    }
    Ok(())
}

fn first_device(r: &Rig) -> Result<Handle, String> {
    let list = egl!(r, c"eglQueryDevicesEXT", (i32, *mut Handle, *mut i32) -> u32);
    let (mut devices, mut count) = ([std::ptr::null_mut(); 8], 0);
    let known = unsafe { list(8, devices.as_mut_ptr(), &mut count) };
    so(known == 1 && count > 0 && !devices[0].is_null(), || format!("{count} devices"))?;
    Ok(devices[0])
}

fn devices(r: &Rig) -> Outcome {
    let of_display = egl!(r, c"eglQueryDisplayAttribEXT", (Handle, i32, *mut isize) -> u32);
    let about = egl!(r, c"eglQueryDeviceStringEXT", (Handle, i32) -> *const c_char);
    so(!unsafe { about(first_device(r)?, 0x3055) }.is_null(), || "a device without a list of extensions".into())?;
    let mut device = 0;
    let known = unsafe { of_display(r.ctx.egl().display, 0x322C, &mut device) };
    so(known == 1 && device != 0, || "the display has no device".into())
}

/// A display of this kind comes to life.
fn display(r: &Rig, platform: u32, native: Handle) -> Outcome {
    let get = egl!(r, c"eglGetPlatformDisplayEXT", (u32, Handle, Attributes) -> Handle);
    let start = egl!(r, c"eglInitialize", (Handle, *mut i32, *mut i32) -> u32);
    let display = unsafe { get(platform, native, std::ptr::null()) };
    so(!display.is_null(), || "no display".into())?;
    let mut version = [0; 2];
    let [major, minor] = &mut version;
    let works = unsafe { start(display, major, minor) };
    so(works == 1 && version[0] >= 1, || format!("the display does not start ({version:?})"))
}

fn display_of_a_device(r: &Rig) -> Outcome {
    display(r, DEVICE, first_device(r)?)
}

/// A display of any kind that needs no window system.
fn some_display(r: &Rig) -> Outcome {
    if r.offers("EGL_MESA_platform_surfaceless") {
        display(r, SURFACELESS, std::ptr::null_mut())
    } else if r.offers("EGL_EXT_platform_device") {
        display_of_a_device(r)
    } else {
        display(r, GBM, outside::buffer_manager()?)
    }
}

/// What a display of this process has for a GPU, if it is asked to take that one.
fn chosen_device(r: &Rig) -> Outcome {
    let of_display = egl!(r, c"eglQueryDisplayAttribEXT", (Handle, i32, *mut isize) -> u32);
    let get = egl!(r, c"eglGetPlatformDisplay", (u32, Handle, *const isize) -> Handle);
    let start = egl!(r, c"eglInitialize", (Handle, *mut i32, *mut i32) -> u32);
    let (mut device, mut got) = (0, 0);
    unsafe {
        so(of_display(r.ctx.egl().display, 0x322C, &mut device) == 1, || "the display has no device".into())?;
        let wish = [0x322C, device, NONE as isize]; // EGL_DEVICE_EXT
        let display = get(SURFACELESS, std::ptr::null_mut(), wish.as_ptr());
        so(!display.is_null(), || "no display with a device".into())?;
        so(start(display, std::ptr::null_mut(), std::ptr::null_mut()) == 1, || "the display does not start".into())?;
        of_display(display, 0x322C, &mut got);
    }
    so(got == device, || "the display has another device".into())
}

// ---- Configurations ----

fn about_config(r: &Rig, config: Handle, what: i32) -> Result<i32, String> {
    let ask = egl!(r, c"eglGetConfigAttrib", (Handle, Handle, i32, *mut i32) -> u32);
    let mut v = -1;
    let known = unsafe { ask(r.ctx.egl().display, config, what, &mut v) };
    so(known == 1, || format!("nobody knows 0x{what:x} of a config")).map(|()| v)
}

/// The config says which of the APIs that it can draw with are right in all details.
fn conformant(r: &Rig) -> Outcome {
    let config = r.ctx.egl().config;
    let [conformant, renderable] = [0x3042, 0x3040].map(|what| about_config(r, config, what));
    let (conformant, renderable) = (conformant?, renderable?);
    so(renderable & 4 != 0 && conformant & !0x7F == 0, || format!("0x{conformant:x} of 0x{renderable:x}"))
}

/// Configs come in the order of their groups.
fn groups(r: &Rig) -> Outcome {
    let choose = egl!(r, c"eglChooseConfig", (Handle, Attributes, *mut Handle, i32, *mut i32) -> u32);
    let (mut configs, mut count) = ([std::ptr::null_mut(); 256], 0);
    // EGL_SURFACE_TYPE: also those that are not for windows
    let any = [0x3033, 0, NONE];
    let known = unsafe { choose(r.ctx.egl().display, any.as_ptr(), configs.as_mut_ptr(), 256, &mut count) };
    so(known == 1 && count > 0, || format!("{count} configs"))?;
    let groups: Result<Vec<i32>, String> =
        configs[..count as usize].iter().map(|&config| about_config(r, config, 0x34C0)).collect();
    so(groups?.is_sorted(), || "a later config is in an earlier group".into())
}

/// How many bits each channel may be squeezed into.
fn rates(r: &Rig) -> Outcome {
    let ask = egl!(r, c"eglQuerySupportedCompressionRatesEXT", (Handle, Handle, *const isize, *mut i32, i32, *mut i32) -> u32);
    let (egl, mut list, mut count) = (r.ctx.egl(), [0; 16], -1);
    let known = unsafe { ask(egl.display, egl.config, std::ptr::null(), list.as_mut_ptr(), 16, &mut count) };
    so(known == 1 && (0..=16).contains(&count), || format!("{count} rates"))?;
    let valid = list[..count as usize].iter().all(|rate| (0x34B1..=0x34BF).contains(rate));
    so(valid, || format!("the rates are {:x?}", &list[..count as usize]))
}

/// What EGL can do before there is a display.
fn without_a_display(r: &Rig) -> Outcome {
    let ask = egl!(r, c"eglQueryString", (Handle, i32) -> *const c_char);
    let list = unsafe { ask(std::ptr::null_mut(), 0x3055) };
    so(!list.is_null(), || "no list of extensions without a display".into())?;
    let list = unsafe { CStr::from_ptr(list) }.to_string_lossy();
    so(has_extension_token(&list, r.name), || format!("it is not in its own list: {list}"))
}
