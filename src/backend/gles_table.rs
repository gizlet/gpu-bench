//! Every command of OpenGL ES 2.0, 3.0 and 3.1, from Khronos' `gl.xml`.
//!
//! `gles_sweep` calls each one and looks at what it did. A driver can answer
//! `eglGetProcAddress` for a command that it does not have: libglvnd hands out
//! a stub that does nothing. So an address alone proves nothing.

#![allow(non_snake_case, clippy::missing_transmute_annotations)]

use super::gles_ffi::*;
use std::ffi::{c_char, c_void, CStr};

pub type GLsync = *mut c_void;

/// What a command that does not exist answers.
pub trait Nothing {
    const NOTHING: Self;
}
impl Nothing for () {
    const NOTHING: Self = ();
}
impl Nothing for u8 {
    const NOTHING: Self = 0;
}
impl Nothing for i32 {
    const NOTHING: Self = 0;
}
impl Nothing for u32 {
    const NOTHING: Self = 0;
}
impl<T> Nothing for *const T {
    const NOTHING: Self = std::ptr::null();
}
impl<T> Nothing for *mut T {
    const NOTHING: Self = std::ptr::null_mut();
}

pub struct Command {
    pub name: &'static str,
    /// The version of OpenGL ES that introduced it, times ten.
    pub es: u8,
    /// The first core version of desktop OpenGL that has it, times ten.
    pub desktop: u8,
}

macro_rules! commands {
    ($($es:literal $desktop:literal $name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        pub const COMMANDS: &[Command] = &[$(Command { name: stringify!($name), es: $es, desktop: $desktop },)*];

        /// The address of each command, as far as the driver gives one.
        pub struct Commands {
            $(pub $name: Option<unsafe extern "system" fn($($arg),*) $(-> $ret)?>,)*
        }

        impl Commands {
            pub fn load(get: &dyn Fn(&CStr) -> *const c_void) -> Self {
                Self {
                    $($name: {
                        let p = get(CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap());
                        if p.is_null() { None } else { Some(unsafe { std::mem::transmute(p) }) }
                    },)*
                }
            }

            pub fn exists(&self, name: &str) -> bool {
                match name {
                    $(stringify!($name) => self.$name.is_some(),)*
                    _ => false,
                }
            }
        }
    };
}

commands! {
    20 13 glActiveTexture(GLenum);
    20 20 glAttachShader(GLuint, GLuint);
    20 20 glBindAttribLocation(GLuint, GLuint, *const c_char);
    20 15 glBindBuffer(GLenum, GLuint);
    20 30 glBindFramebuffer(GLenum, GLuint);
    20 30 glBindRenderbuffer(GLenum, GLuint);
    20 11 glBindTexture(GLenum, GLuint);
    20 14 glBlendColor(GLfloat, GLfloat, GLfloat, GLfloat);
    20 14 glBlendEquation(GLenum);
    20 20 glBlendEquationSeparate(GLenum, GLenum);
    20 10 glBlendFunc(GLenum, GLenum);
    20 14 glBlendFuncSeparate(GLenum, GLenum, GLenum, GLenum);
    20 15 glBufferData(GLenum, GLsizeiptr, *const c_void, GLenum);
    20 15 glBufferSubData(GLenum, GLintptr, GLsizeiptr, *const c_void);
    20 30 glCheckFramebufferStatus(GLenum) -> GLenum;
    20 10 glClear(GLbitfield);
    20 10 glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);
    20 41 glClearDepthf(GLfloat);
    20 10 glClearStencil(GLint);
    20 10 glColorMask(GLboolean, GLboolean, GLboolean, GLboolean);
    20 20 glCompileShader(GLuint);
    20 13 glCompressedTexImage2D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, *const c_void);
    20 13 glCompressedTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, *const c_void);
    20 11 glCopyTexImage2D(GLenum, GLint, GLenum, GLint, GLint, GLsizei, GLsizei, GLint);
    20 11 glCopyTexSubImage2D(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei);
    20 20 glCreateProgram() -> GLuint;
    20 20 glCreateShader(GLenum) -> GLuint;
    20 10 glCullFace(GLenum);
    20 15 glDeleteBuffers(GLsizei, *const GLuint);
    20 30 glDeleteFramebuffers(GLsizei, *const GLuint);
    20 20 glDeleteProgram(GLuint);
    20 30 glDeleteRenderbuffers(GLsizei, *const GLuint);
    20 20 glDeleteShader(GLuint);
    20 11 glDeleteTextures(GLsizei, *const GLuint);
    20 10 glDepthFunc(GLenum);
    20 10 glDepthMask(GLboolean);
    20 41 glDepthRangef(GLfloat, GLfloat);
    20 20 glDetachShader(GLuint, GLuint);
    20 10 glDisable(GLenum);
    20 20 glDisableVertexAttribArray(GLuint);
    20 11 glDrawArrays(GLenum, GLint, GLsizei);
    20 11 glDrawElements(GLenum, GLsizei, GLenum, *const c_void);
    20 10 glEnable(GLenum);
    20 20 glEnableVertexAttribArray(GLuint);
    20 10 glFinish();
    20 10 glFlush();
    20 30 glFramebufferRenderbuffer(GLenum, GLenum, GLenum, GLuint);
    20 30 glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
    20 10 glFrontFace(GLenum);
    20 15 glGenBuffers(GLsizei, *mut GLuint);
    20 30 glGenFramebuffers(GLsizei, *mut GLuint);
    20 30 glGenRenderbuffers(GLsizei, *mut GLuint);
    20 11 glGenTextures(GLsizei, *mut GLuint);
    20 30 glGenerateMipmap(GLenum);
    20 20 glGetActiveAttrib(GLuint, GLuint, GLsizei, *mut GLsizei, *mut GLint, *mut GLenum, *mut c_char);
    20 20 glGetActiveUniform(GLuint, GLuint, GLsizei, *mut GLsizei, *mut GLint, *mut GLenum, *mut c_char);
    20 20 glGetAttachedShaders(GLuint, GLsizei, *mut GLsizei, *mut GLuint);
    20 20 glGetAttribLocation(GLuint, *const c_char) -> GLint;
    20 10 glGetBooleanv(GLenum, *mut GLboolean);
    20 15 glGetBufferParameteriv(GLenum, GLenum, *mut GLint);
    20 10 glGetError() -> GLenum;
    20 10 glGetFloatv(GLenum, *mut GLfloat);
    20 30 glGetFramebufferAttachmentParameteriv(GLenum, GLenum, GLenum, *mut GLint);
    20 10 glGetIntegerv(GLenum, *mut GLint);
    20 20 glGetProgramInfoLog(GLuint, GLsizei, *mut GLsizei, *mut c_char);
    20 20 glGetProgramiv(GLuint, GLenum, *mut GLint);
    20 30 glGetRenderbufferParameteriv(GLenum, GLenum, *mut GLint);
    20 20 glGetShaderInfoLog(GLuint, GLsizei, *mut GLsizei, *mut c_char);
    20 41 glGetShaderPrecisionFormat(GLenum, GLenum, *mut GLint, *mut GLint);
    20 20 glGetShaderSource(GLuint, GLsizei, *mut GLsizei, *mut c_char);
    20 20 glGetShaderiv(GLuint, GLenum, *mut GLint);
    20 10 glGetString(GLenum) -> *const u8;
    20 10 glGetTexParameterfv(GLenum, GLenum, *mut GLfloat);
    20 10 glGetTexParameteriv(GLenum, GLenum, *mut GLint);
    20 20 glGetUniformLocation(GLuint, *const c_char) -> GLint;
    20 20 glGetUniformfv(GLuint, GLint, *mut GLfloat);
    20 20 glGetUniformiv(GLuint, GLint, *mut GLint);
    20 20 glGetVertexAttribPointerv(GLuint, GLenum, *mut *mut c_void);
    20 20 glGetVertexAttribfv(GLuint, GLenum, *mut GLfloat);
    20 20 glGetVertexAttribiv(GLuint, GLenum, *mut GLint);
    20 10 glHint(GLenum, GLenum);
    20 15 glIsBuffer(GLuint) -> GLboolean;
    20 10 glIsEnabled(GLenum) -> GLboolean;
    20 30 glIsFramebuffer(GLuint) -> GLboolean;
    20 20 glIsProgram(GLuint) -> GLboolean;
    20 30 glIsRenderbuffer(GLuint) -> GLboolean;
    20 20 glIsShader(GLuint) -> GLboolean;
    20 11 glIsTexture(GLuint) -> GLboolean;
    20 10 glLineWidth(GLfloat);
    20 20 glLinkProgram(GLuint);
    20 10 glPixelStorei(GLenum, GLint);
    20 11 glPolygonOffset(GLfloat, GLfloat);
    20 10 glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void);
    20 41 glReleaseShaderCompiler();
    20 30 glRenderbufferStorage(GLenum, GLenum, GLsizei, GLsizei);
    20 13 glSampleCoverage(GLfloat, GLboolean);
    20 10 glScissor(GLint, GLint, GLsizei, GLsizei);
    20 41 glShaderBinary(GLsizei, *const GLuint, GLenum, *const c_void, GLsizei);
    20 20 glShaderSource(GLuint, GLsizei, *const *const c_char, *const GLint);
    20 10 glStencilFunc(GLenum, GLint, GLuint);
    20 20 glStencilFuncSeparate(GLenum, GLenum, GLint, GLuint);
    20 10 glStencilMask(GLuint);
    20 20 glStencilMaskSeparate(GLenum, GLuint);
    20 10 glStencilOp(GLenum, GLenum, GLenum);
    20 20 glStencilOpSeparate(GLenum, GLenum, GLenum, GLenum);
    20 10 glTexImage2D(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, *const c_void);
    20 10 glTexParameterf(GLenum, GLenum, GLfloat);
    20 10 glTexParameterfv(GLenum, GLenum, *const GLfloat);
    20 10 glTexParameteri(GLenum, GLenum, GLint);
    20 10 glTexParameteriv(GLenum, GLenum, *const GLint);
    20 11 glTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *const c_void);
    20 20 glUniform1f(GLint, GLfloat);
    20 20 glUniform1fv(GLint, GLsizei, *const GLfloat);
    20 20 glUniform1i(GLint, GLint);
    20 20 glUniform1iv(GLint, GLsizei, *const GLint);
    20 20 glUniform2f(GLint, GLfloat, GLfloat);
    20 20 glUniform2fv(GLint, GLsizei, *const GLfloat);
    20 20 glUniform2i(GLint, GLint, GLint);
    20 20 glUniform2iv(GLint, GLsizei, *const GLint);
    20 20 glUniform3f(GLint, GLfloat, GLfloat, GLfloat);
    20 20 glUniform3fv(GLint, GLsizei, *const GLfloat);
    20 20 glUniform3i(GLint, GLint, GLint, GLint);
    20 20 glUniform3iv(GLint, GLsizei, *const GLint);
    20 20 glUniform4f(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
    20 20 glUniform4fv(GLint, GLsizei, *const GLfloat);
    20 20 glUniform4i(GLint, GLint, GLint, GLint, GLint);
    20 20 glUniform4iv(GLint, GLsizei, *const GLint);
    20 20 glUniformMatrix2fv(GLint, GLsizei, GLboolean, *const GLfloat);
    20 20 glUniformMatrix3fv(GLint, GLsizei, GLboolean, *const GLfloat);
    20 20 glUniformMatrix4fv(GLint, GLsizei, GLboolean, *const GLfloat);
    20 20 glUseProgram(GLuint);
    20 20 glValidateProgram(GLuint);
    20 20 glVertexAttrib1f(GLuint, GLfloat);
    20 20 glVertexAttrib1fv(GLuint, *const GLfloat);
    20 20 glVertexAttrib2f(GLuint, GLfloat, GLfloat);
    20 20 glVertexAttrib2fv(GLuint, *const GLfloat);
    20 20 glVertexAttrib3f(GLuint, GLfloat, GLfloat, GLfloat);
    20 20 glVertexAttrib3fv(GLuint, *const GLfloat);
    20 20 glVertexAttrib4f(GLuint, GLfloat, GLfloat, GLfloat, GLfloat);
    20 20 glVertexAttrib4fv(GLuint, *const GLfloat);
    20 20 glVertexAttribPointer(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void);
    20 10 glViewport(GLint, GLint, GLsizei, GLsizei);
    30 15 glBeginQuery(GLenum, GLuint);
    30 30 glBeginTransformFeedback(GLenum);
    30 30 glBindBufferBase(GLenum, GLuint, GLuint);
    30 30 glBindBufferRange(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);
    30 33 glBindSampler(GLuint, GLuint);
    30 40 glBindTransformFeedback(GLenum, GLuint);
    30 30 glBindVertexArray(GLuint);
    30 30 glBlitFramebuffer(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
    30 30 glClearBufferfi(GLenum, GLint, GLfloat, GLint);
    30 30 glClearBufferfv(GLenum, GLint, *const GLfloat);
    30 30 glClearBufferiv(GLenum, GLint, *const GLint);
    30 30 glClearBufferuiv(GLenum, GLint, *const GLuint);
    30 32 glClientWaitSync(GLsync, GLbitfield, u64) -> GLenum;
    30 13 glCompressedTexImage3D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, *const c_void);
    30 13 glCompressedTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLsizei, *const c_void);
    30 31 glCopyBufferSubData(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);
    30 12 glCopyTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei);
    30 15 glDeleteQueries(GLsizei, *const GLuint);
    30 33 glDeleteSamplers(GLsizei, *const GLuint);
    30 32 glDeleteSync(GLsync);
    30 40 glDeleteTransformFeedbacks(GLsizei, *const GLuint);
    30 30 glDeleteVertexArrays(GLsizei, *const GLuint);
    30 31 glDrawArraysInstanced(GLenum, GLint, GLsizei, GLsizei);
    30 20 glDrawBuffers(GLsizei, *const GLenum);
    30 31 glDrawElementsInstanced(GLenum, GLsizei, GLenum, *const c_void, GLsizei);
    30 12 glDrawRangeElements(GLenum, GLuint, GLuint, GLsizei, GLenum, *const c_void);
    30 15 glEndQuery(GLenum);
    30 30 glEndTransformFeedback();
    30 32 glFenceSync(GLenum, GLbitfield) -> GLsync;
    30 30 glFlushMappedBufferRange(GLenum, GLintptr, GLsizeiptr);
    30 30 glFramebufferTextureLayer(GLenum, GLenum, GLuint, GLint, GLint);
    30 15 glGenQueries(GLsizei, *mut GLuint);
    30 33 glGenSamplers(GLsizei, *mut GLuint);
    30 40 glGenTransformFeedbacks(GLsizei, *mut GLuint);
    30 30 glGenVertexArrays(GLsizei, *mut GLuint);
    30 31 glGetActiveUniformBlockName(GLuint, GLuint, GLsizei, *mut GLsizei, *mut c_char);
    30 31 glGetActiveUniformBlockiv(GLuint, GLuint, GLenum, *mut GLint);
    30 31 glGetActiveUniformsiv(GLuint, GLsizei, *const GLuint, GLenum, *mut GLint);
    30 32 glGetBufferParameteri64v(GLenum, GLenum, *mut i64);
    30 15 glGetBufferPointerv(GLenum, GLenum, *mut *mut c_void);
    30 30 glGetFragDataLocation(GLuint, *const c_char) -> GLint;
    30 32 glGetInteger64i_v(GLenum, GLuint, *mut i64);
    30 32 glGetInteger64v(GLenum, *mut i64);
    30 30 glGetIntegeri_v(GLenum, GLuint, *mut GLint);
    30 42 glGetInternalformativ(GLenum, GLenum, GLenum, GLsizei, *mut GLint);
    30 41 glGetProgramBinary(GLuint, GLsizei, *mut GLsizei, *mut GLenum, *mut c_void);
    30 15 glGetQueryObjectuiv(GLuint, GLenum, *mut GLuint);
    30 15 glGetQueryiv(GLenum, GLenum, *mut GLint);
    30 33 glGetSamplerParameterfv(GLuint, GLenum, *mut GLfloat);
    30 33 glGetSamplerParameteriv(GLuint, GLenum, *mut GLint);
    30 30 glGetStringi(GLenum, GLuint) -> *const u8;
    30 32 glGetSynciv(GLsync, GLenum, GLsizei, *mut GLsizei, *mut GLint);
    30 30 glGetTransformFeedbackVarying(GLuint, GLuint, GLsizei, *mut GLsizei, *mut GLsizei, *mut GLenum, *mut c_char);
    30 31 glGetUniformBlockIndex(GLuint, *const c_char) -> GLuint;
    30 31 glGetUniformIndices(GLuint, GLsizei, *const *const c_char, *mut GLuint);
    30 30 glGetUniformuiv(GLuint, GLint, *mut GLuint);
    30 30 glGetVertexAttribIiv(GLuint, GLenum, *mut GLint);
    30 30 glGetVertexAttribIuiv(GLuint, GLenum, *mut GLuint);
    30 43 glInvalidateFramebuffer(GLenum, GLsizei, *const GLenum);
    30 43 glInvalidateSubFramebuffer(GLenum, GLsizei, *const GLenum, GLint, GLint, GLsizei, GLsizei);
    30 15 glIsQuery(GLuint) -> GLboolean;
    30 33 glIsSampler(GLuint) -> GLboolean;
    30 32 glIsSync(GLsync) -> GLboolean;
    30 40 glIsTransformFeedback(GLuint) -> GLboolean;
    30 30 glIsVertexArray(GLuint) -> GLboolean;
    30 30 glMapBufferRange(GLenum, GLintptr, GLsizeiptr, GLbitfield) -> *mut c_void;
    30 40 glPauseTransformFeedback();
    30 41 glProgramBinary(GLuint, GLenum, *const c_void, GLsizei);
    30 41 glProgramParameteri(GLuint, GLenum, GLint);
    30 10 glReadBuffer(GLenum);
    30 30 glRenderbufferStorageMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    30 40 glResumeTransformFeedback();
    30 33 glSamplerParameterf(GLuint, GLenum, GLfloat);
    30 33 glSamplerParameterfv(GLuint, GLenum, *const GLfloat);
    30 33 glSamplerParameteri(GLuint, GLenum, GLint);
    30 33 glSamplerParameteriv(GLuint, GLenum, *const GLint);
    30 12 glTexImage3D(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, *const c_void);
    30 42 glTexStorage2D(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    30 42 glTexStorage3D(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
    30 12 glTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, *const c_void);
    30 30 glTransformFeedbackVaryings(GLuint, GLsizei, *const *const c_char, GLenum);
    30 30 glUniform1ui(GLint, GLuint);
    30 30 glUniform1uiv(GLint, GLsizei, *const GLuint);
    30 30 glUniform2ui(GLint, GLuint, GLuint);
    30 30 glUniform2uiv(GLint, GLsizei, *const GLuint);
    30 30 glUniform3ui(GLint, GLuint, GLuint, GLuint);
    30 30 glUniform3uiv(GLint, GLsizei, *const GLuint);
    30 30 glUniform4ui(GLint, GLuint, GLuint, GLuint, GLuint);
    30 30 glUniform4uiv(GLint, GLsizei, *const GLuint);
    30 31 glUniformBlockBinding(GLuint, GLuint, GLuint);
    30 21 glUniformMatrix2x3fv(GLint, GLsizei, GLboolean, *const GLfloat);
    30 21 glUniformMatrix2x4fv(GLint, GLsizei, GLboolean, *const GLfloat);
    30 21 glUniformMatrix3x2fv(GLint, GLsizei, GLboolean, *const GLfloat);
    30 21 glUniformMatrix3x4fv(GLint, GLsizei, GLboolean, *const GLfloat);
    30 21 glUniformMatrix4x2fv(GLint, GLsizei, GLboolean, *const GLfloat);
    30 21 glUniformMatrix4x3fv(GLint, GLsizei, GLboolean, *const GLfloat);
    30 15 glUnmapBuffer(GLenum) -> GLboolean;
    30 33 glVertexAttribDivisor(GLuint, GLuint);
    30 30 glVertexAttribI4i(GLuint, GLint, GLint, GLint, GLint);
    30 30 glVertexAttribI4iv(GLuint, *const GLint);
    30 30 glVertexAttribI4ui(GLuint, GLuint, GLuint, GLuint, GLuint);
    30 30 glVertexAttribI4uiv(GLuint, *const GLuint);
    30 30 glVertexAttribIPointer(GLuint, GLint, GLenum, GLsizei, *const c_void);
    30 32 glWaitSync(GLsync, GLbitfield, u64);
    31 41 glActiveShaderProgram(GLuint, GLuint);
    31 42 glBindImageTexture(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
    31 41 glBindProgramPipeline(GLuint);
    31 43 glBindVertexBuffer(GLuint, GLuint, GLintptr, GLsizei);
    31 41 glCreateShaderProgramv(GLenum, GLsizei, *const *const c_char) -> GLuint;
    31 41 glDeleteProgramPipelines(GLsizei, *const GLuint);
    31 43 glDispatchCompute(GLuint, GLuint, GLuint);
    31 43 glDispatchComputeIndirect(GLintptr);
    31 40 glDrawArraysIndirect(GLenum, *const c_void);
    31 40 glDrawElementsIndirect(GLenum, GLenum, *const c_void);
    31 43 glFramebufferParameteri(GLenum, GLenum, GLint);
    31 41 glGenProgramPipelines(GLsizei, *mut GLuint);
    31 30 glGetBooleani_v(GLenum, GLuint, *mut GLboolean);
    31 43 glGetFramebufferParameteriv(GLenum, GLenum, *mut GLint);
    31 32 glGetMultisamplefv(GLenum, GLuint, *mut GLfloat);
    31 43 glGetProgramInterfaceiv(GLuint, GLenum, GLenum, *mut GLint);
    31 41 glGetProgramPipelineInfoLog(GLuint, GLsizei, *mut GLsizei, *mut c_char);
    31 41 glGetProgramPipelineiv(GLuint, GLenum, *mut GLint);
    31 43 glGetProgramResourceIndex(GLuint, GLenum, *const c_char) -> GLuint;
    31 43 glGetProgramResourceLocation(GLuint, GLenum, *const c_char) -> GLint;
    31 43 glGetProgramResourceName(GLuint, GLenum, GLuint, GLsizei, *mut GLsizei, *mut c_char);
    31 43 glGetProgramResourceiv(GLuint, GLenum, GLuint, GLsizei, *const GLenum, GLsizei, *mut GLsizei, *mut GLint);
    31 10 glGetTexLevelParameterfv(GLenum, GLint, GLenum, *mut GLfloat);
    31 10 glGetTexLevelParameteriv(GLenum, GLint, GLenum, *mut GLint);
    31 41 glIsProgramPipeline(GLuint) -> GLboolean;
    31 42 glMemoryBarrier(GLbitfield);
    31 45 glMemoryBarrierByRegion(GLbitfield);
    31 41 glProgramUniform1f(GLuint, GLint, GLfloat);
    31 41 glProgramUniform1fv(GLuint, GLint, GLsizei, *const GLfloat);
    31 41 glProgramUniform1i(GLuint, GLint, GLint);
    31 41 glProgramUniform1iv(GLuint, GLint, GLsizei, *const GLint);
    31 41 glProgramUniform1ui(GLuint, GLint, GLuint);
    31 41 glProgramUniform1uiv(GLuint, GLint, GLsizei, *const GLuint);
    31 41 glProgramUniform2f(GLuint, GLint, GLfloat, GLfloat);
    31 41 glProgramUniform2fv(GLuint, GLint, GLsizei, *const GLfloat);
    31 41 glProgramUniform2i(GLuint, GLint, GLint, GLint);
    31 41 glProgramUniform2iv(GLuint, GLint, GLsizei, *const GLint);
    31 41 glProgramUniform2ui(GLuint, GLint, GLuint, GLuint);
    31 41 glProgramUniform2uiv(GLuint, GLint, GLsizei, *const GLuint);
    31 41 glProgramUniform3f(GLuint, GLint, GLfloat, GLfloat, GLfloat);
    31 41 glProgramUniform3fv(GLuint, GLint, GLsizei, *const GLfloat);
    31 41 glProgramUniform3i(GLuint, GLint, GLint, GLint, GLint);
    31 41 glProgramUniform3iv(GLuint, GLint, GLsizei, *const GLint);
    31 41 glProgramUniform3ui(GLuint, GLint, GLuint, GLuint, GLuint);
    31 41 glProgramUniform3uiv(GLuint, GLint, GLsizei, *const GLuint);
    31 41 glProgramUniform4f(GLuint, GLint, GLfloat, GLfloat, GLfloat, GLfloat);
    31 41 glProgramUniform4fv(GLuint, GLint, GLsizei, *const GLfloat);
    31 41 glProgramUniform4i(GLuint, GLint, GLint, GLint, GLint, GLint);
    31 41 glProgramUniform4iv(GLuint, GLint, GLsizei, *const GLint);
    31 41 glProgramUniform4ui(GLuint, GLint, GLuint, GLuint, GLuint, GLuint);
    31 41 glProgramUniform4uiv(GLuint, GLint, GLsizei, *const GLuint);
    31 41 glProgramUniformMatrix2fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix2x3fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix2x4fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix3fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix3x2fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix3x4fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix4fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix4x2fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 41 glProgramUniformMatrix4x3fv(GLuint, GLint, GLsizei, GLboolean, *const GLfloat);
    31 32 glSampleMaski(GLuint, GLbitfield);
    31 43 glTexStorage2DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
    31 41 glUseProgramStages(GLuint, GLbitfield, GLuint);
    31 41 glValidateProgramPipeline(GLuint);
    31 43 glVertexAttribBinding(GLuint, GLuint);
    31 43 glVertexAttribFormat(GLuint, GLint, GLenum, GLboolean, GLuint);
    31 43 glVertexAttribIFormat(GLuint, GLint, GLenum, GLuint);
    31 43 glVertexBindingDivisor(GLuint, GLuint);
}
