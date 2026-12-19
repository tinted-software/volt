// Gen9 command and state layouts adapted from mesa.v (Copyright 2026 Theo Paris).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Target,
    Vertex,
    Instruction,
    Surface,
    Dynamic,
}

pub(crate) struct Reloc {
    pub target: Role,
    pub offset: u64,
    pub delta: u32,
    pub read_domains: u32,
    pub write_domain: u32,
}

pub(crate) struct Batch {
    pub words: Vec<u32>,
    pub relocs: Vec<Reloc>,
}

pub(crate) struct Draw {
    pub batch: Batch,
    pub surface: [u32; 64],
    pub dynamic: [u32; 128],
    pub surface_reloc: Reloc,
}

const DOMAIN_RENDER: u32 = 0x02;
const STRIDE: u32 = 48;
// Gen9 i915 MOCS index 2: cached (the index occupies MOCS bits 6:1).
const MOCS: u32 = 2 << 1;
const BINDING_TABLE: u32 = 192;
const BLEND: u32 = 0;
const COLOR_CALC: u32 = 64;
const CC_VIEWPORT: u32 = 128;
const SF_CLIP_VIEWPORT: u32 = 192;
const SCISSOR: u32 = 256;
const VF_SYNC: u32 = 504;

const DEPTH_FLUSH: u32 = 1 << 0;
const STATE_INVALIDATE: u32 = 1 << 2;
const CONSTANT_INVALIDATE: u32 = 1 << 3;
const VF_INVALIDATE: u32 = 1 << 4;
const DC_FLUSH: u32 = 1 << 5;
const TEXTURE_INVALIDATE: u32 = 1 << 10;
const INSTRUCTION_INVALIDATE: u32 = 1 << 11;
const RENDER_FLUSH: u32 = 1 << 12;
const DEPTH_STALL: u32 = 1 << 13;
const WRITE_IMMEDIATE: u32 = 1 << 14;
const CS_STALL: u32 = 1 << 20;

impl Reloc {
    fn new(target: Role, offset: u64, delta: u32, write: bool) -> Self {
        Self {
            target,
            offset,
            delta,
            read_domains: DOMAIN_RENDER,
            write_domain: if write { DOMAIN_RENDER } else { 0 },
        }
    }
}

impl Batch {
    fn address(&mut self, target: Role, delta: u32, write: bool) {
        self.relocs.push(Reloc::new(
            target,
            self.words.len() as u64 * 4,
            delta,
            write,
        ));
        self.words.extend([0, 0]);
    }

    fn header(&mut self, opcode: u32, subopcode: u32, dwords: usize) {
        self.words
            .push(0x7800_0000 | opcode << 24 | subopcode << 16 | (dwords as u32 - 2));
    }

    fn packet(&mut self, opcode: u32, subopcode: u32, payload: &[u32]) {
        self.header(opcode, subopcode, payload.len() + 1);
        self.words.extend_from_slice(payload);
    }

    fn state(&mut self, subopcode: u32, payload: &[u32]) {
        self.packet(0, subopcode, payload);
    }

    fn pipe_control(&mut self, flags: u32) {
        self.packet(2, 0, &[flags, 0, 0, 0, 0]);
    }

    fn finish(&mut self) {
        self.words.push(0x0500_0000); // MI_BATCH_BUFFER_END
        if self.words.len() % 2 != 0 {
            self.words.push(0); // MI_NOOP, execbuffer requires 8-byte length alignment
        }
    }
}

pub(crate) fn clear(width: u32, height: u32, pitch: u32, color: u32) -> Batch {
    let mut batch = Batch {
        words: Vec::with_capacity(8),
        relocs: Vec::with_capacity(1),
    };
    batch.words.extend([
        (2 << 29) | (0x50 << 22) | (3 << 20) | 5, // XY_COLOR_BLT, write all channels
        (3 << 24) | (0xf0 << 16) | pitch,         // 32-bit solid pattern copy
        0,
        height << 16 | width, // exclusive bottom-right corner
    ]);
    batch.address(Role::Target, 0, true);
    batch.words.push(color);
    batch.finish();
    batch
}

fn state_bases(batch: &mut Batch) {
    batch
        .words
        .extend([0x6101_0011, MOCS << 4 | 1, 0, MOCS << 16]); // STATE_BASE_ADDRESS
    for role in [Role::Surface, Role::Dynamic] {
        batch.address(role, MOCS << 4 | 1, false);
    }
    batch.words.extend([0, 0]); // unused indirect object base
    batch.address(Role::Instruction, MOCS << 4 | 1, false);
    batch.words.extend([
        1,
        0x1001,
        1,
        0xffff_f001, // general, dynamic, indirect, instruction bounds
        0,
        0,
        0, // unused bindless surface state
    ]);
}

fn render_surface(width: u32, height: u32, pitch: u32) -> [u32; 64] {
    let mut surface = [0; 64];
    // RENDER_SURFACE_STATE: linear 2D R8G8B8A8_UNORM, HALIGN_4 and VALIGN_4.
    surface[0] = (1 << 29) | (0xc7 << 18) | (1 << 16) | (1 << 14);
    surface[1] = MOCS << 24;
    surface[2] = (height - 1) << 16 | (width - 1);
    surface[3] = pitch - 1;
    surface[7] = (4 << 25) | (5 << 22) | (6 << 19) | (7 << 16); // RGBA channel selects
    // Zero-initialized binding table entry 0 points to the surface state at byte 0.
    surface
}

#[allow(
    clippy::float_arithmetic,
    clippy::indexing_slicing,
    reason = "viewport state uses IEEE-754 values and fixed, in-bounds packet offsets"
)]
fn dynamic_state(width: u32, height: u32, [x, y, w, h]: [i32; 4]) -> [u32; 128] {
    let mut dynamic = [0; 128];
    // Blend and color calculation are disabled; clamp both ends to RT format.
    dynamic[BLEND as usize / 4 + 2] = 0xb;
    dynamic[CC_VIEWPORT as usize / 4 + 1] = 1.0_f32.to_bits();

    let (x, y, w, h) = (x as f32, y as f32, w as f32, h as f32);
    // GL's lower-left window convention is inverted on the top-left target.
    let top = height as f32 - y - h;
    let sf = &mut dynamic[SF_CLIP_VIEWPORT as usize / 4..][..16];
    for (word, value) in sf.iter_mut().zip([
        w * 0.5,
        -h * 0.5,
        0.5,
        x + w * 0.5,
        top + h * 0.5,
        0.5,
        0.0,
        0.0,
        // Clip to canonical NDC instead of using an expanded guardband.
        -1.0,
        1.0,
        -1.0,
        1.0,
        x,
        x + w - 1.0,
        top,
        top + h - 1.0,
    ]) {
        *word = value.to_bits();
    }
    dynamic[SCISSOR as usize / 4 + 1] = (height - 1) << 16 | (width - 1);
    dynamic
}

pub(crate) fn draw(
    width: u32,
    height: u32,
    pitch: u32,
    viewport: [i32; 4],
    count: u32,
    ps_offset: u32,
) -> Draw {
    let mut b = Batch {
        words: Vec::with_capacity(288),
        relocs: Vec::with_capacity(5),
    };
    // Flush writes and then invalidate reads before selecting the 3D pipeline.
    b.pipe_control(CS_STALL | RENDER_FLUSH | DEPTH_FLUSH | DC_FLUSH);
    let invalidate =
        STATE_INVALIDATE | CONSTANT_INVALIDATE | TEXTURE_INVALIDATE | INSTRUCTION_INVALIDATE;
    b.pipe_control(invalidate);
    b.words.push(0x6904_0300); // PIPELINE_SELECT, 3D and mask bits for selection
    state_bases(&mut b);
    b.pipe_control(invalidate);
    // Gen9 VF invalidation requires a preceding null PIPE_CONTROL and a
    // post-sync write. Use the final, otherwise unused qword of dynamic state.
    b.pipe_control(0);
    b.header(2, 0, 6);
    b.words.push(CS_STALL | VF_INVALIDATE | WRITE_IMMEDIATE);
    b.address(Role::Dynamic, VF_SYNC, true);
    b.words.extend([0, 0]);

    // Push regions in KiB, followed by URB allocations in 8 KiB units.
    b.packet(1, 18, &[2]); // PUSH_CONSTANT_ALLOC_VS
    b.packet(1, 22, &[2 << 16 | 2]); // PUSH_CONSTANT_ALLOC_PS
    b.state(48, &[4 << 25 | 64]); // URB_VS: 64 entries of 64 bytes
    for subopcode in [49, 50, 51] {
        // URB_HS, URB_DS, URB_GS
        b.state(subopcode, &[5 << 25]);
    }

    b.header(0, 8, 5); // VERTEX_BUFFERS: one buffer
    b.words.push(MOCS << 16 | 1 << 14 | STRIDE);
    b.address(Role::Vertex, 0, false);
    b.words.push(count * STRIDE);
    // Two valid R32G32B32A32_FLOAT elements (position, RGBA). The final
    // vec4 is padding; the VS reads two 32-byte URB units from g2.
    b.state(9, &[1 << 25, 0x1111_0000, 1 << 25 | 16, 0x1111_0000]); // VERTEX_ELEMENTS
    b.state(12, &[0]); // VF: no cut index or component packing
    b.state(73, &[0, 0]); // VF_INSTANCING: per-vertex element 0
    b.state(73, &[1, 0]); // VF_INSTANCING: per-vertex element 1
    b.state(74, &[0]); // VF_SGVS: no system-generated vertex/instance IDs
    b.state(75, &[4]); // VF_TOPOLOGY: TRILIST

    b.state(21, &[0; 10]); // CONSTANT_VS: no push constants read
    b.state(
        16,
        &[
            // VS: kernel at instruction offset 0, SIMD8, g2 payload
            0,
            0,
            0,
            0,
            0,
            2 << 20 | 2 << 11,
            63 << 23 | 1 << 10 | 1 << 2 | 1,
            2 << 16,
        ],
    );
    b.state(27, &[0; 8]); // HS
    b.state(29, &[0; 10]); // DS
    b.state(17, &[0; 9]); // GS
    b.state(28, &[0; 3]); // TE
    b.state(30, &[0; 4]); // STREAMOUT

    b.state(18, &[1 << 10, 1 << 31 | 1 << 28 | 1 << 26, 1 << 5]); // CLIP: OpenGL, viewport 0
    b.state(19, &[1 << 10 | 1 << 1, 0, 0]); // SF: viewport transform
    b.state(80, &[1 << 26 | 1 << 21 | 1 << 16 | 1, 0, 0, 0]); // RASTER: no cull; clip near/far
    // SBE: VUE read offset 1 skips header/position; one read unit and
    // one interpolant, with all four components of varying 0 active.
    b.state(
        31,
        &[
            1 << 29 | 1 << 28 | 1 << 22 | 1 << 21 | 1 << 11 | 1 << 5,
            0,
            0,
            3,
            0,
        ],
    );
    b.state(81, &[0; 10]); // SBE_SWIZ: attribute 0 comes from varying 0
    b.state(20, &[1 << 31 | 1 << 11]); // WM: perspective pixel barycentrics
    b.state(82, &[0; 4]); // WM_HZ_OP: disabled
    b.state(13, &[0]); // MULTISAMPLE: single sample at pixel center
    b.state(24, &[1]); // SAMPLE_MASK

    b.state(33, &[SF_CLIP_VIEWPORT]); // VIEWPORT_STATE_POINTERS_SF_CLIP
    b.state(35, &[CC_VIEWPORT]); // VIEWPORT_STATE_POINTERS_CC
    b.state(15, &[SCISSOR]); // SCISSOR_STATE_POINTERS
    b.packet(1, 0, &[0, (height - 1) << 16 | (width - 1), 0]); // DRAWING_RECTANGLE

    b.state(23, &[0; 10]); // CONSTANT_PS: no push constants read
    b.state(
        32,
        &[
            // PS: SIMD8, one binding, attribute planes start at g4
            ps_offset,
            0,
            1 << 18,
            0,
            0,
            63 << 23 | 1,
            4 << 16,
            0,
            0,
            0,
            0,
        ],
    );
    b.state(79, &[1 << 31 | 1 << 8]); // PS_EXTRA: valid, attribute enable
    b.state(77, &[1 << 30]); // PS_BLEND: writeable RT, no blending
    b.state(14, &[COLOR_CALC | 1]); // CC_STATE_POINTERS
    b.state(36, &[BLEND | 1]); // BLEND_STATE_POINTERS
    b.state(78, &[0; 3]); // WM_DEPTH_STENCIL: both disabled
    // Reset the complete depth/stencil state after draining prior depth work.
    b.pipe_control(DEPTH_STALL);
    b.pipe_control(DEPTH_FLUSH);
    b.pipe_control(DEPTH_STALL);
    b.state(5, &[7 << 29, 0, 0, 0, MOCS, 0, 0]); // DEPTH_BUFFER: NULL
    b.state(7, &[MOCS << 25, 0, 0, 0]); // HIER_DEPTH_BUFFER
    b.state(6, &[MOCS << 22, 0, 0, 0]); // STENCIL_BUFFER
    b.state(4, &[0, 0]); // CLEAR_PARAMS: no depth clear
    b.state(42, &[BINDING_TABLE]); // BINDING_TABLE_POINTERS_PS: BTI 0 = RT
    b.state(47, &[0]); // SAMPLER_STATE_POINTERS_PS: no samplers

    b.packet(3, 0, &[4, count, 0, 1, 0, 0]); // 3DPRIMITIVE: sequential TRILIST
    b.pipe_control(CS_STALL | RENDER_FLUSH | DC_FLUSH);
    b.finish();

    Draw {
        batch: b,
        surface: render_surface(width, height, pitch),
        dynamic: dynamic_state(width, height, viewport),
        surface_reloc: Reloc::new(Role::Target, 32, 0, true),
    }
}
