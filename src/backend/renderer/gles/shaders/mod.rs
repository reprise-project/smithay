mod implicit;

use std::{ffi::CStr, fmt::Write};

pub use implicit::*;

// define constants
/// No alpha shader define
pub const NO_ALPHA: &str = "NO_ALPHA";
/// External texture shader define
pub const EXTERNAL: &str = "EXTERNAL";
/// Debug flags shader define
pub const DEBUG_FLAGS: &str = "DEBUG_FLAGS";

use super::*;

/// Compiles a shader variant.
///
/// # Safety
///
/// You must call this only when it is safe to compile shaders with GL.
pub unsafe fn compile_shader(
    gl: &ffi::Gles2,
    variant: ffi::types::GLuint,
    src: &str,
) -> Result<ffi::types::GLuint, GlesError> {
    let shader = gl.CreateShader(variant);
    if shader == 0 {
        return Err(GlesError::CreateShaderObject);
    }

    gl.ShaderSource(
        shader,
        1,
        &src.as_ptr() as *const *const u8 as *const *const ffi::types::GLchar,
        &(src.len() as i32) as *const _,
    );
    gl.CompileShader(shader);

    let mut status = ffi::FALSE as i32;
    gl.GetShaderiv(shader, ffi::COMPILE_STATUS, &mut status as *mut _);
    if status == ffi::FALSE as i32 {
        let mut max_len = 0;
        gl.GetShaderiv(shader, ffi::INFO_LOG_LENGTH, &mut max_len as *mut _);

        let mut error = Vec::with_capacity(max_len as usize);
        let mut len = 0;
        gl.GetShaderInfoLog(
            shader,
            max_len as _,
            &mut len as *mut _,
            error.as_mut_ptr() as *mut _,
        );
        error.set_len(len as usize);

        error!(
            "[GL] {}",
            std::str::from_utf8(&error).unwrap_or("<Error Message no utf8>")
        );

        gl.DeleteShader(shader);
        return Err(GlesError::ShaderCompileError);
    }

    Ok(shader)
}

/// Compiles and links a shader program.
///
/// # Safety
///
/// You must call this only when it is safe to compile and link shaders with GL.
pub unsafe fn link_program(
    gl: &ffi::Gles2,
    vert_src: &str,
    frag_src: &str,
) -> Result<ffi::types::GLuint, GlesError> {
    let vert = compile_shader(gl, ffi::VERTEX_SHADER, vert_src)?;
    let frag = compile_shader(gl, ffi::FRAGMENT_SHADER, frag_src)?;
    let program = gl.CreateProgram();
    gl.AttachShader(program, vert);
    gl.AttachShader(program, frag);
    gl.LinkProgram(program);
    gl.DetachShader(program, vert);
    gl.DetachShader(program, frag);
    gl.DeleteShader(vert);
    gl.DeleteShader(frag);

    let mut status = ffi::FALSE as i32;
    gl.GetProgramiv(program, ffi::LINK_STATUS, &mut status as *mut _);
    if status == ffi::FALSE as i32 {
        let mut max_len = 0;
        gl.GetProgramiv(program, ffi::INFO_LOG_LENGTH, &mut max_len as *mut _);

        let mut error = Vec::with_capacity(max_len as usize);
        let mut len = 0;
        gl.GetProgramInfoLog(
            program,
            max_len as _,
            &mut len as *mut _,
            error.as_mut_ptr() as *mut _,
        );
        error.set_len(len as usize);

        error!(
            "[GL] {}",
            std::str::from_utf8(&error).unwrap_or("<Error Message no utf8>")
        );

        gl.DeleteProgram(program);
        return Err(GlesError::ProgramLinkError);
    }

    Ok(program)
}

/// Links the `now` variants of a texture shader; the others link on their first draw
/// ([`GlesTexProgram::linked`]).
pub(super) unsafe fn texture_program(
    gl: &ffi::Gles2,
    src: &str,
    additional_uniforms: &[UniformName<'_>],
    now: &[TexVariant],
    destruction_callback_sender: Sender<CleanupResource>,
) -> Result<GlesTexProgram, GlesError> {
    let program = GlesTexProgramInner {
        src: src.to_owned(),
        additional_uniforms: additional_uniforms
            .iter()
            .map(|uniform| UniformName::new(uniform.name.clone().into_owned(), uniform.type_))
            .collect(),
        variants: Default::default(),
        destruction_callback_sender,
    };
    for &variant in now {
        let linked = link_texture_variant(gl, &program, variant, false)?;
        let _ = program.variants[variant as usize][0].set(Some(linked));
    }
    Ok(GlesTexProgram(Arc::new(program)))
}

/// Links one variant of a texture shader.
///
/// # Safety
///
/// The GL context of `gl` must be current.
pub(super) unsafe fn link_texture_variant(
    gl: &ffi::Gles2,
    shader: &GlesTexProgramInner,
    variant: TexVariant,
    debug: bool,
) -> Result<GlesTexProgramInternal, GlesError> {
    let defines = variant
        .define()
        .into_iter()
        .chain(debug.then_some(shaders::DEBUG_FLAGS))
        .fold(String::new(), |mut defines, define| {
            let _ = writeln!(defines, "#define {define}");
            defines
        });
    let program = link_program(
        gl,
        shaders::VERTEX_SHADER,
        &shader.src.replace("//_DEFINES_", &defines),
    )?;
    let uniform = |name: &CStr| gl.GetUniformLocation(program, name.as_ptr() as *const ffi::types::GLchar);
    let attrib = |name: &CStr| gl.GetAttribLocation(program, name.as_ptr() as *const ffi::types::GLchar);

    Ok(GlesTexProgramInternal {
        program,
        uniform_tex: uniform(c"tex"),
        uniform_matrix: uniform(c"matrix"),
        uniform_tex_matrix: uniform(c"tex_matrix"),
        uniform_alpha: uniform(c"alpha"),
        uniform_tint: uniform(c"tint"),
        attrib_vert: attrib(c"vert"),
        attrib_vert_position: attrib(c"vert_position"),
        additional_uniforms: shader
            .additional_uniforms
            .iter()
            .map(|desc| {
                let name = CString::new(desc.name.as_bytes()).expect("Interior null in name");
                (
                    desc.name.clone().into_owned(),
                    UniformDesc {
                        location: uniform(&name),
                        type_: desc.type_,
                    },
                )
            })
            .collect(),
    })
}

pub(super) unsafe fn solid_program(gl: &ffi::Gles2) -> Result<GlesSolidProgram, GlesError> {
    let program = link_program(gl, shaders::VERTEX_SHADER_SOLID, shaders::FRAGMENT_SHADER_SOLID)?;

    let matrix = c"matrix";
    let color = c"color";
    let vert = c"vert";
    let position = c"position";

    Ok(GlesSolidProgram {
        program,
        uniform_matrix: gl.GetUniformLocation(program, matrix.as_ptr() as *const ffi::types::GLchar),
        uniform_color: gl.GetUniformLocation(program, color.as_ptr() as *const ffi::types::GLchar),
        attrib_vert: gl.GetAttribLocation(program, vert.as_ptr() as *const ffi::types::GLchar),
        attrib_position: gl.GetAttribLocation(program, position.as_ptr() as *const ffi::types::GLchar),
    })
}
