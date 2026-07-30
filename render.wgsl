@group(0) @binding(0) var calculated_texture : texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position : vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_idx : u32) -> VertexOutput {
    var out: VertexOutput;
    
    let x = f32(i32(vertex_idx << 1u) & 2) * 2.0 - 1.0;
    let y = f32(i32(vertex_idx & 2u)) * 2.0 - 1.0;
    
    // This now correctly maps to:
    // vertex_idx 0 -> (-1.0, -1.0)
    // vertex_idx 1 -> ( 3.0, -1.0)
    // vertex_idx 2 -> (-1.0,  3.0)
    
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Convert the floating-point screen space position directly to integer pixel coordinates
    let pixel_coords = vec2<i32>(in.position.xy);
    
    // Read the texture directly without a sampler
    return textureLoad(calculated_texture, pixel_coords, 0);
}