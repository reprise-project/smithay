/// OpenGL Shaders
use crate::backend::renderer::gles::*;
use std::sync::OnceLock;

pub(in super::super) const VERTEX_SHADER: &str = include_str!("./texture.vert");
pub(in super::super) const FRAGMENT_SHADER: &str = include_str!("./texture.frag");

pub(in super::super) const VERTEX_SHADER_SOLID: &str = include_str!("./solid.vert");
pub(in super::super) const FRAGMENT_SHADER_SOLID: &str = include_str!("./solid.frag");

#[derive(Debug)]
pub(in super::super) struct GlesTexProgramInternal {
    pub(in super::super) program: ffi::types::GLuint,
    pub(in super::super) uniform_tex: ffi::types::GLint,
    pub(in super::super) uniform_tex_matrix: ffi::types::GLint,
    pub(in super::super) uniform_matrix: ffi::types::GLint,
    pub(in super::super) uniform_alpha: ffi::types::GLint,
    /// `-1`, which GL ignores, in a program without debug flags
    pub(in super::super) uniform_tint: ffi::types::GLint,
    pub(in super::super) attrib_vert: ffi::types::GLint,
    pub(in super::super) attrib_vert_position: ffi::types::GLint,
    pub(in super::super) additional_uniforms: HashMap<String, UniformDesc>,
}

/// Which textures a program of a texture shader samples
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum TexVariant {
    Plain,
    NoAlpha,
    External,
}

impl TexVariant {
    pub(in super::super) fn for_texture(texture: &GlesTextureInternal) -> TexVariant {
        match texture.format {
            _ if texture.is_external => TexVariant::External,
            None => TexVariant::External,
            Some(ffi::BGRA_EXT | ffi::RGBA | ffi::RGBA8 | ffi::RGB10_A2 | ffi::RGBA16F) => {
                if texture.has_alpha {
                    TexVariant::Plain
                } else {
                    TexVariant::NoAlpha
                }
            }
            _ => panic!("Unknown texture type"),
        }
    }

    pub(super) fn define(self) -> Option<&'static str> {
        match self {
            TexVariant::Plain => None,
            TexVariant::NoAlpha => Some(shaders::NO_ALPHA),
            TexVariant::External => Some(shaders::EXTERNAL),
        }
    }
}

/// Gles texture shader
///
/// The program can be used with the same [`GlesRenderer`] it was created with, or one using a
/// shared [`EGLContext`].
#[derive(Debug, Clone)]
pub struct GlesTexProgram(pub(in super::super) Arc<GlesTexProgramInner>);

#[derive(Debug)]
pub(in super::super) struct GlesTexProgramInner {
    pub(super) src: String,
    pub(super) additional_uniforms: Vec<UniformName<'static>>,
    /// By [`TexVariant`], without and with debug flags. Empty until first drawn with, `None` after a
    /// failed link.
    pub(super) variants: [[OnceLock<Option<GlesTexProgramInternal>>; 2]; 3],
    pub(super) destruction_callback_sender: Sender<CleanupResource>,
}

impl GlesTexProgram {
    /// The program for `variant`, linked by the first call that asks for it.
    ///
    /// # Safety
    ///
    /// The GL context of `gl` must be current.
    pub(in super::super) unsafe fn linked(
        &self,
        gl: &ffi::Gles2,
        variant: TexVariant,
        debug_flags: bool,
    ) -> Result<&GlesTexProgramInternal, GlesError> {
        self.0.variants[variant as usize][debug_flags as usize]
            .get_or_init(|| {
                let program = unsafe { shaders::link_texture_variant(gl, &self.0, variant, debug_flags) };
                // Variants link one at a time and seldom, so the compiler's tables need not stay.
                unsafe { gl.ReleaseShaderCompiler() };
                program
                    .inspect_err(|err| {
                        error!("Texture shader variant {variant:?} (debug flags: {debug_flags}): {err}")
                    })
                    .ok()
            })
            .as_ref()
            .ok_or(GlesError::ProgramLinkError)
    }

    /// How many of the variants are linked.
    #[cfg(test)]
    pub(in super::super) fn linked_count(&self) -> usize {
        self.0
            .variants
            .iter()
            .flatten()
            .filter(|v| v.get().is_some())
            .count()
    }
}

impl Drop for GlesTexProgramInner {
    fn drop(&mut self) {
        for variant in self.variants.iter().flatten().filter_map(|v| v.get()?.as_ref()) {
            let _ = self
                .destruction_callback_sender
                .send(CleanupResource::Program(variant.program));
        }
    }
}

#[derive(Debug, Clone)]
pub(in super::super) struct GlesSolidProgram {
    pub(in super::super) program: ffi::types::GLuint,
    pub(in super::super) uniform_matrix: ffi::types::GLint,
    pub(in super::super) uniform_color: ffi::types::GLint,
    pub(in super::super) attrib_vert: ffi::types::GLint,
    pub(in super::super) attrib_position: ffi::types::GLint,
}

/// Gles pixel shader
///
/// The program can be used with the same [`GlesRenderer`] it was created with, or one using a
/// shared [`EGLContext`].
#[derive(Debug, Clone)]
pub struct GlesPixelProgram(pub(in super::super) Arc<GlesPixelProgramInner>);

#[derive(Debug)]
pub(in super::super) struct GlesPixelProgramInner {
    pub(in super::super) normal: GlesPixelProgramInternal,
    pub(in super::super) debug: GlesPixelProgramInternal,
    pub(in super::super) destruction_callback_sender: Sender<CleanupResource>,

    // debug flags
    pub(in super::super) uniform_tint: ffi::types::GLint,
}

#[derive(Debug)]
pub(in super::super) struct GlesPixelProgramInternal {
    pub(in super::super) program: ffi::types::GLuint,
    pub(in super::super) uniform_matrix: ffi::types::GLint,
    pub(in super::super) uniform_tex_matrix: ffi::types::GLint,
    pub(in super::super) uniform_size: ffi::types::GLint,
    pub(in super::super) uniform_alpha: ffi::types::GLint,
    pub(in super::super) attrib_vert: ffi::types::GLint,
    pub(in super::super) attrib_position: ffi::types::GLint,
    pub(in super::super) additional_uniforms: HashMap<String, UniformDesc>,
}

impl Drop for GlesPixelProgramInner {
    fn drop(&mut self) {
        let _ = self
            .destruction_callback_sender
            .send(CleanupResource::Program(self.normal.program));
        let _ = self
            .destruction_callback_sender
            .send(CleanupResource::Program(self.debug.program));
    }
}
