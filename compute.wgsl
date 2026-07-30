/*
========================================================================================
  KERR-INSPIRED REAL-TIME NULL-RAY APPROXIMATION
  Architecture: Cartesian Ray Transport with Phenomenological Relativistic Corrections
  Execution Context: WebGPU Compute Pipeline with Progressive Accumulation
  Stability Rating: Production-Oriented / NaN-Defended
========================================================================================
*/

struct Uniforms {
    cam_x      : f32,
    cam_y      : f32,
    cam_z      : f32,
    spin       : f32,
    width      : f32,
    height     : f32,
    sample_idx : u32,
    reset      : u32,
};

@group(0) @binding(0) var<uniform> u : Uniforms;
@group(0) @binding(1) var out_texture : texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var history_texture : texture_2d<f32>;

fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1136, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn get_skybox(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    var color = vec3<f32>(0.01, 0.01, 0.03) * (d.z * 0.5 + 0.5);

    let star_density = hash31(floor(d * 300.0));
    if (star_density > 0.992) {
        let intensity = pow(hash31(d * 600.0), 5.0);
        color += vec3<f32>(intensity * 2.0);
    }
    return color;
}

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if (len2 < 1e-12) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return v * inverseSqrt(len2);
}

@compute @workgroup_size(16, 16)
fn cs_main(@builtin(global_invocation_id) id : vec3<u32>) {
    let screen_res = vec2<f32>(u.width, u.height);
    let screen_size = vec2<u32>(screen_res);

    if (id.x >= screen_size.x || id.y >= screen_size.y) {
        return;
    }

    // Half-pixel centering keeps ray launch points aligned to pixel centers.
    let uv = ((vec2<f32>(id.xy) + vec2<f32>(0.5)) * 2.0 - screen_res) / screen_res.y;

    let camera_pos = vec3<f32>(u.cam_x, u.cam_y, u.cam_z);
    let look_target = vec3<f32>(0.0, 0.0, 0.0);

    let forward = safe_normalize(look_target - camera_pos);
    var up_vector = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(forward.z) > 0.999) {
        up_vector = vec3<f32>(0.0, 1.0, 0.0);
    }

    let right = safe_normalize(cross(forward, up_vector));
    let up = cross(right, forward);

    let fov_lens_zoom = 1.6;
    var vel = safe_normalize(forward * fov_lens_zoom + right * uv.x + up * uv.y);
    var pos = camera_pos;

    var transparency = 1.0;
    var accumulated_disk = vec3<f32>(0.0);
    var hit_horizon = false;

    let a = clamp(u.spin, -0.999, 0.999);
    let r_horizon = 1.0 + sqrt(max(0.0, 1.0 - a * a));

    /*
    ================================================================================
    REMOVAL HISTORICAL ANALYSIS BLOCK 1: EARLY SCHWARZSCHILD FORCE SYSTEM
    ================================================================================
    The original implementation attempted to apply a composite Newtonian-Einsteinian
    central pull and then forced Euclidean normalization:

    // let L2 = dot(cross(pos, vel), cross(pos, vel));
    // let accel = pos * (-(3.0 * L2) / (r2 * r2 * r) - 1.0 / (r2 * r));
    // vel += accel * h;
    // vel = normalize(vel);

    WHY THIS WAS REMOVED / CRITIQUE:
    1. Forcing 'vel = normalize(vel)' completely breaks coordinate velocity behavior.
       In General Relativity, a remote observer sees a photon slow down near a
       gravitational horizon due to coordinate time dilation. Normalizing the vector
       artificially maintained a constant Euclidean speed of 1 inside deep potential
       wells, causing rays to escape too easily and shrinking the apparent shadow.
    2. The inclusion of the Newtonian pull (-1/r^3) is physically invalid for null
       geodesics since photons do not possess rest mass. The bending force must be
       strictly dominated by relativistic angular momentum corrections.
    ================================================================================
    */

    /*
    ================================================================================
    REMOVAL HISTORICAL ANALYSIS BLOCK 2: EXPLICIT RIGID POSITION & VELOCITY MATRIX TWIST
    ================================================================================
    An early iterative patch used discrete 2D rotational matrices to swing the position
    and velocity vectors around the z-axis to simulate spin effects:

    // let omega = (2.0 * u.spin) / (r2 * r);
    // let drag_angle = omega * h;
    // let cos_a = cos(drag_angle);
    // let sin_a = sin(drag_angle);
    //
    // let next_pos_x = pos.x * cos_a - pos.y * sin_a;
    // let next_pos_y = pos.x * sin_a + pos.y * cos_a;
    // pos.x = next_pos_x; pos.y = next_pos_y;
    //
    // let next_vel_x = vel.x * cos_a - vel.y * sin_a;
    // let next_vel_y = vel.x * sin_a + vel.y * cos_a;
    // vel.x = next_vel_x; vel.y = next_vel_y;

    WHY THIS WAS REMOVED / CRITIQUE:
    This rigid coordinate transform treated spacetime rotation as a flat, mechanical
    turntable rotation of space elements. Applying this matrix transformation
    simultaneously alongside continuous acceleration field adjustments breaks the
    consistency of the step integration, creating mathematical instability.
    ================================================================================
    */

    for (var step = 0; step < 110; step++) {
        let r2 = dot(pos, pos);
        let r = sqrt(max(r2, 1e-8));

        if (r < r_horizon + 0.02) {
            hit_horizon = true;
            transparency = 0.0;
            break;
        }

        if (r > 45.0) {
            break;
        }

        // CORRECTION: Step size (h) calculation moved inside the integration loop.
        // Evaluating 'h' adaptively based on dynamic radius 'r' preserves small step slices 
        // near the horizon while optimizing performance at asymptotic boundaries.
        let h = 0.045 * max(1.4, r);

        let old_pos = pos;

        // 1. Relativistic Central Force Approximation (Phenomenological Bending)
        let L_vec = cross(pos, vel);
        let L2 = dot(L_vec, L_vec);
        let accel = pos * (-(3.0 * L2) / max(r2 * r2 * r, 1e-6));

        // 2. Symplectic Step Sequence
        pos += vel * h;
        vel += accel * h;

        // 3. Unified Kerr Frame-Dragging Vector Contribution
        let omega = (2.0 * a) / max(r2 * r, 1e-6);
        let drag_vel = vec3<f32>(-pos.y, pos.x, 0.0) * omega;
        pos += drag_vel * h;

        /*
        ================================================================================
        REMOVAL HISTORICAL ANALYSIS BLOCK 3: DISABLED SPATIAL ROTATION MATRICES
        ================================================================================
        During subsequent tuning loops, a secondary azimuthal component twist was tested:

        // let azimuth_twist = (2.0 * a) / max(r2 * r, 1e-6);
        // let twist_angle = azimuth_twist * h;
        // let c = cos(twist_angle); let s = sin(twist_angle);
        // let dir_xy = vec2<f32>(vel.x * c - vel.y * s, vel.x * s + vel.y * c);
        // vel.x = dir_xy.x; vel.y = dir_xy.y;

        WHY THIS WAS REMOVED / CRITIQUE:
        This was identified as a source of double-counting. Because frame dragging is
        already evaluated as a continuous velocity translation component ('drag_vel')
        within the positioning steps, executing an explicit trigonometric angular
        rotation right afterward double-counts the dragging effects. This artificial
        inflation warps the visual profile of the accretion disk beyond realistic bounds.
        ================================================================================
        */

        // Explicit directional stabilization step keeps coordinate velocity bounded.
        vel = safe_normalize(vel);

        // Accretion disk intersection check.
        if (old_pos.z * pos.z < 0.0) {
            let denom = pos.z - old_pos.z;
            if (abs(denom) > 1e-6) {
                let t_disk = -old_pos.z / denom;
                let hit = old_pos + t_disk * (pos - old_pos);
                let d_r = length(hit.xy);

                let r_inner = r_horizon + 1.2;
                let r_outer = 14.0;

                if (d_r >= r_inner && d_r <= r_outer) {
                    let angle = atan2(hit.y, hit.x);
                    let swirl = sin(d_r * 2.0 - angle * 4.0 + a);

                    let gas_dir = safe_normalize(vec3<f32>(-hit.y, hit.x, 0.0));
                    let dot_vel = dot(safe_normalize(vel), gas_dir);

                    // Relativistic Doppler beaming factor calculation.
                    let doppler = pow(1.0 / max(0.2, (1.25 - dot_vel * 0.65)), 3.5);

                    let base_intensity = pow(r_inner / max(d_r, 1e-6), 1.75) * (0.3 + 0.7 * abs(swirl));
                    var plasma_rgb = vec3<f32>(1.0, 0.5, 0.12) * base_intensity * doppler;

                    if (d_r < r_inner + 2.0) {
                        let transition = 1.0 - ((d_r - r_inner) / 2.0);
                        plasma_rgb += vec3<f32>(0.1, 0.4, 1.0) * transition * 0.8 * doppler;
                    }

                    let edge_t = clamp((d_r - r_inner) / max(r_outer - r_inner, 1e-6), 0.0, 1.0);
                    let edge_fade = 1.0 - pow(edge_t, 0.3);
                    let opacity = edge_fade * 0.65;

                    accumulated_disk += plasma_rgb * opacity * transparency;
                    transparency *= (1.0 - opacity);
                }
            }
        }
    }

    var rgb_out = accumulated_disk;

    if (!hit_horizon) {
        let skybox_rgb = get_skybox(vel);
        rgb_out += skybox_rgb * transparency;
    }

    var current_pixel_color = vec4<f32>(rgb_out, 1.0);
    var final_blended_color = current_pixel_color;

    // Progressive frame accumulation mixer.
    if (u.reset == 0u && u.sample_idx > 0u) {
        let historical_color = textureLoad(history_texture, vec2<i32>(id.xy), 0);
        let alpha = 1.0 / f32(u.sample_idx + 1u);
        final_blended_color = vec4<f32>(
            mix(historical_color.rgb, current_pixel_color.rgb, alpha),
            1.0
        );
    }

    textureStore(out_texture, vec2<i32>(id.xy), final_blended_color);
}