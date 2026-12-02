//! Fixed-function uniform layout and GLES2 shader/program bookkeeping.
//!
//! The WGSL fixed-function shader that used to live here was the behavioral
//! spec for all per-fragment math (texenv, alpha test, fog, the
//! `(z+w)*0.5` clip-Z remap); that math now lives in `vantage-shader`'s
//! portable fragment pipeline.

use crate::gles::types::*;
use alloc::string::String;
use alloc::vec::Vec;
use hashbrown::HashMap;

/// Memory layout for fixed-function uniform buffer (must match WGSL alignment rules).
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct FixedFunctionUniforms {
    pub model_view: [f32; 16],
    pub projection: [f32; 16],
    pub texture_matrix: [f32; 16],
    pub normal_matrix: [f32; 16],
    pub color: [f32; 4],
    pub fog_color: [f32; 4],
    // x = start, y = end, z = density, w = mode (0=none, 1=linear, 2=exp, 3=exp2)
    pub fog_params: [f32; 4],
    pub light0_dir: [f32; 4],
    pub light0_diffuse: [f32; 4],
    pub light0_ambient: [f32; 4],
    pub light1_dir: [f32; 4],
    pub light1_diffuse: [f32; 4],
    pub light1_ambient: [f32; 4],
    pub light_model_ambient: [f32; 4],
    // x = texture_enabled, y = lighting_enabled, z = fog_enabled, w = alpha_test_func
    pub flags: [u32; 4],
    // x = alpha_ref, y = tex_gen_enabled, z = rescale_normal, w = pad
    pub alpha_ref: [f32; 4],
    pub tex_gen_s: [f32; 4],
    pub tex_gen_t: [f32; 4],
}

impl Default for FixedFunctionUniforms {
    fn default() -> Self {
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        Self {
            model_view: identity,
            projection: identity,
            texture_matrix: identity,
            normal_matrix: identity,
            color: [1.0, 1.0, 1.0, 1.0],
            fog_color: [0.0, 0.0, 0.0, 1.0],
            fog_params: [0.0, 1.0, 1.0, 0.0],
            light0_dir: [0.0, 0.0, -1.0, 0.0],
            light0_diffuse: [1.0, 1.0, 1.0, 1.0],
            light0_ambient: [0.0, 0.0, 0.0, 1.0],
            light1_dir: [0.0, 0.0, -1.0, 0.0],
            light1_diffuse: [1.0, 1.0, 1.0, 1.0],
            light1_ambient: [0.0, 0.0, 0.0, 1.0],
            light_model_ambient: [0.2, 0.2, 0.2, 1.0],
            flags: [0, 0, 0, 7], // alpha_test_func = GL_ALWAYS (7)
            alpha_ref: [0.0, 0.0, 0.0, 0.0],
            tex_gen_s: [0.0; 4],
            tex_gen_t: [0.0; 4],
        }
    }
}

// ============================================================================
// GLES2 Shader and Program emulation
// ============================================================================

#[derive(Debug, Clone)]
pub struct ShaderObject {
    pub id: u32,
    pub shader_type: u32, // GL_VERTEX_SHADER, GL_FRAGMENT_SHADER
    pub source: String,
    pub compiled: bool,
    pub info_log: String,
}

#[derive(Debug, Clone)]
pub struct ProgramObject {
    pub id: u32,
    pub attached_shaders: Vec<u32>,
    pub linked: bool,
    pub info_log: String,
    pub uniforms_f32: HashMap<i32, Vec<f32>>,
    pub uniforms_i32: HashMap<i32, Vec<i32>>,
    pub uniform_names: HashMap<String, i32>,
    pub attrib_names: HashMap<String, i32>,
    pub explicit_attribs: HashMap<String, u32>,
    pub uniform_types: HashMap<i32, String>,
    pub attrib_types: HashMap<i32, String>,
    pub next_uniform_loc: i32,
    pub next_attrib_loc: i32,
}

impl ProgramObject {
    pub fn new(id: u32) -> Self {
        Self {
            id,
            attached_shaders: Vec::new(),
            linked: false,
            info_log: String::new(),
            uniforms_f32: HashMap::new(),
            uniforms_i32: HashMap::new(),
            uniform_names: HashMap::new(),
            attrib_names: HashMap::new(),
            explicit_attribs: HashMap::new(),
            uniform_types: HashMap::new(),
            attrib_types: HashMap::new(),
            next_uniform_loc: 0,
            next_attrib_loc: 0,
        }
    }

    pub fn link(&mut self, shaders: &HashMap<u32, ShaderObject>) {
        self.uniform_names.clear();
        self.attrib_names.clear();
        self.uniform_types.clear();
        self.attrib_types.clear();
        self.next_uniform_loc = 0;
        self.next_attrib_loc = 0;

        for (name, &loc) in &self.explicit_attribs {
            self.attrib_names.insert(name.clone(), loc as i32);
            self.next_attrib_loc = self.next_attrib_loc.max(loc as i32 + 1);
        }

        for &sid in &self.attached_shaders {
            let Some(sh) = shaders.get(&sid) else {
                continue;
            };
            let is_vert = sh.shader_type == GL_VERTEX_SHADER;
            for raw_line in sh.source.lines() {
                let line = raw_line.split("//").next().unwrap_or("").trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let layout_loc = parse_layout_location(line);
                let decl = if let Some(idx) = line.find(')')
                    && line.starts_with("layout")
                {
                    line[idx + 1..].trim()
                } else {
                    line
                };
                let decl = decl.trim_end_matches(';').trim();
                let parts: Vec<&str> = decl.split_whitespace().collect();
                if parts.len() < 3 {
                    continue;
                }
                let kw = parts[0];
                let ty = parts[1];
                let raw_name = parts[2]
                    .split('[')
                    .next()
                    .unwrap_or(parts[2])
                    .trim_end_matches(',');
                if raw_name.is_empty() {
                    continue;
                }

                if kw == "uniform" {
                    if !self.uniform_names.contains_key(raw_name) {
                        let loc = self.next_uniform_loc;
                        self.next_uniform_loc += 1;
                        self.uniform_names.insert(String::from(raw_name), loc);
                        self.uniform_types.insert(loc, String::from(ty));
                    }
                } else if is_vert && (kw == "attribute" || kw == "in") {
                    if let Some(&loc) = self.attrib_names.get(raw_name) {
                        self.attrib_types.insert(loc, String::from(ty));
                    } else {
                        let loc = if let Some(l) = layout_loc {
                            self.next_attrib_loc = self.next_attrib_loc.max(l + 1);
                            l
                        } else {
                            let mut candidate = self.next_attrib_loc;
                            while self.attrib_names.values().any(|&v| v == candidate) {
                                candidate += 1;
                            }
                            self.next_attrib_loc = candidate + 1;
                            candidate
                        };
                        self.attrib_names.insert(String::from(raw_name), loc);
                        self.attrib_types.insert(loc, String::from(ty));
                    }
                }
            }
        }
        self.linked = true;
    }

    fn find_attrib_by_candidates(&self, candidates: &[&str]) -> Option<usize> {
        for &c in candidates {
            if let Some(&loc) = self.attrib_names.get(c)
                && loc >= 0
            {
                return Some(loc as usize);
            }
        }
        for (name, &loc) in &self.attrib_names {
            if loc >= 0 && candidates.iter().any(|c| name.eq_ignore_ascii_case(c)) {
                return Some(loc as usize);
            }
        }
        None
    }

    pub fn position_attrib_location(&self) -> Option<usize> {
        if let Some(loc) =
            self.find_attrib_by_candidates(&["Position", "position", "a_position", "aPos", "pos"])
        {
            return Some(loc);
        }
        self.attrib_types
            .iter()
            .filter(|&(&loc, ty)| loc >= 0 && matches!(ty.as_str(), "vec2" | "vec3" | "vec4"))
            .min_by_key(|&(&loc, _)| loc)
            .map(|(&loc, _)| loc as usize)
    }

    pub fn color_attrib_location(&self) -> Option<usize> {
        self.find_attrib_by_candidates(&["Color", "color", "a_color", "aColor", "col"])
    }

    pub fn texcoord_attrib_location(&self) -> Option<usize> {
        self.find_attrib_by_candidates(&[
            "UV",
            "uv",
            "TexCoord",
            "texcoord",
            "a_texcoord",
            "aTexCoord",
            "texCoord",
        ])
    }

    pub fn normal_attrib_location(&self) -> Option<usize> {
        self.find_attrib_by_candidates(&["Normal", "normal", "a_normal", "aNormal"])
    }

    pub fn mvp_mat4(&self) -> Option<[f32; 16]> {
        for cand in [
            "ProjMtx",
            "ModelViewProjectionMatrix",
            "u_mvp",
            "mvp",
            "u_proj",
        ] {
            if let Some(&loc) = self.uniform_names.get(cand)
                && let Some(vals) = self.uniforms_f32.get(&loc)
                && vals.len() >= 16
            {
                let mut m = [0.0f32; 16];
                m.copy_from_slice(&vals[..16]);
                return Some(m);
            }
        }
        for (&loc, ty) in &self.uniform_types {
            if ty == "mat4"
                && let Some(vals) = self.uniforms_f32.get(&loc)
                && vals.len() >= 16
            {
                let mut m = [0.0f32; 16];
                m.copy_from_slice(&vals[..16]);
                return Some(m);
            }
        }
        None
    }

    pub fn sampler_unit(&self) -> Option<usize> {
        for (&loc, ty) in &self.uniform_types {
            if ty == "sampler2D" {
                let unit = self
                    .uniforms_i32
                    .get(&loc)
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0);
                return Some(unit.max(0) as usize);
            }
        }
        None
    }
}

fn parse_layout_location(line: &str) -> Option<i32> {
    if !line.starts_with("layout") {
        return None;
    }
    let open = line.find('(')?;
    let close = line.find(')')?;
    let inside = &line[open + 1..close];
    for part in inside.split(',') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix("location") {
            let num = rest.trim().strip_prefix('=')?.trim();
            if let Ok(v) = num.parse::<i32>() {
                return Some(v);
            }
        }
    }
    None
}
