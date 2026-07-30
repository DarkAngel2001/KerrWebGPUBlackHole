# Kerr WebGPU Engine: Heuristic Relativistic Space Renderer

A real-time WebGPU compute pipeline that renders a Kerr-inspired black hole scene using a high-performance Cartesian ray transport approximation. The engine avoids the extreme computational overhead of analytical elliptic integrals or strict geodesic tracking along curved Boyer-Lindquist coordinate systems. Instead, it utilizes an optimized, numerically stable heuristic approach to map key relativistic visual phenomena directly onto a flat Cartesian integration grid inside a browser-friendly compute pass.

---

## 1. Architectural Philosophy

The engine prioritizes mathematical stability, performance, and deterministic execution times over exact gravitational metric solvers. It is structurally engineered as a production-ready WebGPU rendering container using the following principles:

- **Isotropic Cartesian Grid:** Photons are tracked through standard Euclidean space where coordinate intervals map directly to spatial locations.
- **Heuristic Corrections:** Trajectory curving is evaluated as a continuous force-like acceleration vector, combined with a continuous velocity field vector representing the frame-dragging effect.
- **Directional Stabilization:** To prevent cumulative floating-point rounding errors and numeric drift from tearing ray paths apart under extreme curvature conditions, direction vectors are actively stabilized while keeping coordinate velocities bound to relativistic limits.
- **Arithmetic Exception Defense (NaN Prevention):** * Launch points are shifted via sub-pixel half-pixel centering (`+0.5`) to decouple alignment loops from raw pixel integers.
- Vector calculations are wrapped inside a protective `safe_normalize` helper to insulate the pipeline against zero-length vector faults (`len2 < 1e-12`).

---

## 2. Core Simulation Model

The compute shader (`compute.wgsl`) launches a single thread per target display pixel using explicit resource definitions mapped across `@workgroup_size(16, 16)` invocation grids. Each thread constructs a camera ray path from uniform position variables, forms an orthonormal viewing basis (`forward`, `right`, `up`), and marches the ray backward into the potential well using a bounded iteration loop.

### Relativistic Bending Approximation

Because photons lack rest mass, standard Newtonian gravity ($\propto 1/r^2$) is invalid. The engine models gravitational lensing via a relativistic angular momentum fallback calculation:

$$\vec{a}_{\text{bend}} = \vec{x} \cdot \left( \frac{-3\Vert{}\vec{L}\Vert{}^2}{\max(r^5, 10^{-6})} \right)$$

Where $\vec{x}$ represents the current spatial position vector and $\vec{L} = \vec{x} \times \vec{v}$ represents the orbital angular momentum of the photon. This cubic acceleration modifier simulates light capture boundaries and generates visually accurate Einstein ring warping structures.

### Frame Dragging (Lense-Thirring Simulation)

The rotation of the black hole dragging the local fabric of spacetime is represented as a continuous azimuthal velocity field contribution. The engine evaluates this rotation exclusively as a vector translation component applied to the positions during the marching sequence, avoiding rigid coordinate rotation matrices that break integration consistency:

$$\omega = \frac{2a}{\max(r^3, 10^{-6})}$$

$$\vec{v}_{\text{drag}} = \begin{bmatrix} -y \\ x \\ 0 \end{bmatrix} \cdot \omega$$

$$\text{pos} += \vec{v}_{\text{drag}} \cdot h$$

This continuous field approach ensures that the disk visually warps along the direction of the spin parameter $a$ without double-counting spatial adjustments across step intervals.

### Doppler-Beamed Disk Shading

When a ray crosses the equatorial disk plane ($z = 0$) within the defined boundaries ($r_{\text{inner}} \le d_r \le r_{\text{outer}}$), the shader calculates the local plasma luminosity using a relativistic Doppler beaming factor:

$$D = \left( \frac{1}{\max(0.2, 1.25 - (\vec{v}_{\text{ray}} \cdot \vec{v}_{\text{gas}}) \cdot 0.65)} \right)^{3.5}$$

Where $\vec{v}_{\text{gas}}$ is the normalized tangent vector of the rotating disk plasma. This creates the characteristic visual asymmetry where material spinning toward the camera shifts into a high-intensity core, while material receding on the opposite side suffers severe luminosity dimming.

---

## 3. Adaptive Marching Mechanics

To balance numerical accuracy with hardware thread budgets, the step size $h$ is evaluated dynamically *inside* the integration loop at every iteration:

$$h = 0.**045** \cdot \max(1.4, \, r)$$

- **Horizon Bounds Optimization:** When the ray approaches the high-curvature threshold ($r \to r_{\text{horizon}}$), the step size smoothly drops to a micro-stride limit ($0.**045** \times 1.4 = 0.**063**$). This fine spatial resolution prevents discretization errors from overshooting the event horizon interface and eliminates bleeding artifacts.
- **Far-Field Acceleration:** As the ray moves away from the coordinate center toward asymptotic space, the step size grows linearly with the radius, reducing the total iteration counts required to clear the scene.
- **Early Terminations:** The marching loop halts immediately if a ray drops beneath the event horizon capture radius ($r < r_{\text{horizon}} + 0.02$) or escapes past the far-field boundary cutoff ($r > 45.0$).

---

## 4. Frame Accumulation & Temporal Mixing

To produce noise-free, anti-aliased renderings of lensed star fields and accretion disk sweeps without the spatial performance hit of multi-sample anti-aliasing (**MSAA**), the engine integrates a **Progressive Temporal Accumulation Mixer**.

When the camera remains stationary, the hosting script increments a global sample tracking uniform (`sample_idx`). The compute shader loads the previous frame state from a texture asset and applies a proportional linear blend:

$$\text{Color}_{\text{Blended}} = \text{mix}\left(\text{Color}_{\text{Historical}}, \, \text{Color}_{\text{Current}}, \, \frac{1.0}{\text{sample\_idx} + 1.0}\right)$$

Whenever user input changes camera vectors or updates the spin metric, the host updates the `reset` uniform flag to 1, clearing the accumulation history buffer instantly to bypass temporal ghosting during camera motion.

---

## 5. WebGPU Resource Layout & Bindings

The uniform storage block layout enforces strict WebGPU structural alignment principles, maintaining predictable 16-byte boundaries natively without explicit alignment overrides or empty padding fields:

### Uniform Buffer Layout Structure

```wgsl
struct Uniforms {
    cam_x      : f32,      // Camera Position X Coordinate
    cam_y      : f32,      // Camera Position Y Coordinate
    cam_z      : f32,      // Camera Position Z Coordinate
    spin       : f32,      // Spin parameter 'a' [-0.**999**, 0.**999**]
    width      : f32,      // Execution Viewport Width
    height     : f32,      // Execution Viewport Height
    sample_idx : u32,      // Temporal Progressive Sample Tracking Index
    reset      : u32,      // History Cache Clear Command Flag
};

```

### Pipeline Resource Declarations

The shader exposes explicit bindings to the WebGPU resource group framework:

- **`@group(0) @binding(0)`**: `var<uniform> u : Uniforms;`
Provides camera positions, rendering dimensions, spin weights, and pipeline lifecycle markers.
- **`@group(0) @binding(1)`**: `var out_texture : texture_storage_2d<rgba32float, write>;`
The high-precision, writable storage destination texture container hosting finished calculations.
- **`@group(0) @binding(2)`**: `var history_texture : texture_2d<f32>;`
The read-only texture asset storing previous spatial data arrays for progressive blending passes.

---

## 6. Project Architecture & File Breakdown

The repository is divided into discrete functional modules separating raw ray processing, hosting runtime pipelines, and development server execution:

- **`compute.wgsl`**: The computational engine core containing the procedural star field generators (`hash31`, `get_skybox`), safety normalization checks, and the main path integration shader entry point `cs_main`.
- **`render.wgsl`**: A low-overhead display fragment module. It constructs a single procedural fullscreen triangle layout directly inside the vertex stage (`vs_main`) without memory-bound vertex buffers, querying pixels exactly using un-sampled `textureLoad` lookups to bypass hardware interpolation overhead.
- **`app.js`**: The host JavaScript application script. Handles WebGPU hardware initialization, instantiates double-buffered texture targets (`ping-pong` rendering buffers), manages canvas sizing parameters, maps mouse drag events to camera positions, and manages the execution loops.
- **`index.html`**: App layout framework defining canvas rendering nodes and an absolute user interface overlay tracking progressive frame indices and spin controls.
- **`server.py`**: A dedicated local testing server script. Explicitly initializes and maps `.wgsl` extensions to plain-text streams (`text/plain`) to prevent cross-origin fetch rejections while passing aggressive cache-busting headers during active development loops.

---

## 7. Runtime Processing Flow

For every pixel thread scheduled inside the WebGPU pipeline, the `cs_main` compute worker executes the following sequential pipeline path:

```
[Screen Space ID] ──> Apply Half-Pixel Offsets & Establish Vector Camera Rays
    │
    ▼
[Adaptive Step Loop] ──> Compute Localized Stride Stride: h = 0.**045** * max(1.4, r)
    │
    ▼
[Acceleration Phase] ──> Apply Relativistic Bending & Localized Spin Field Additions
    │
    ▼
[Intersection Check] ──> Evaluate Plane Crossings (Is Ray Inside r_inner to r_outer?)
    ├──> **YES**: Calculate Doppler Beaming, Swirl Patterns, and Opacity
    └──> NO: Continue Marching Loop
    │
    ▼
[Horizon Boundary Check] ──> Catch Singularity Captures (r < r_horizon + 0.02) -> Terminate
    │
    ▼
[Celestial Fallback] ──> Missing Horizon -> Load Star Matrix via Ray Velocity Vectors
    │
    ▼
[Temporal Blend Pass] ──> Mix Output Data onto History Texture Nodes via Sample Indice Weights
    │
    ▼
[Texture Storage Map] ──> Write Finalized Pixels to Render Array Outputs

```

---

## 8. Development Launch Sequence

To initialize and view the engine locally without running into security constraints surrounding cross-origin asset streaming (`fetch`), leverage the integrated Python developer utility:

- Ensure a standard Python 3 installation environment is configured on your local workstation.
- Clone all project modules (`index.html`, `app.js`, `compute.wgsl`, `render.wgsl`, `server.py`) into an identical directory workspace. 
- Open a system terminal shell pointing to that folder directory and run: 

```
python server.py
```
- Launch any modern web browser containing native WebGPU capabilities and go to:
```
 [http://localhost:8000]
```
## 9. System Requirements

## 1. Hardware Requirements

### Minimum Requirements
* **GPU:** Integrated Graphics supporting WebGPU / Direct3D 12 / Vulkan / Metal (e.g., Intel UHD Graphics 620, AMD Radeon Vega 8, Apple M1)
* **VRAM:** 1 GB dedicated or shared memory
* **CPU:** Quad-core processor (Intel Core i3, AMD Ryzen 3, or Apple Silicon)
* **RAM:** 8 GB System RAM
* **Display:** 1080p resolution (1920×1080)

### Recommended Requirements
* **GPU:** Dedicated Graphics Card with native WGSL compute shader hardware acceleration (e.g., NVIDIA GeForce RTX 2060, AMD Radeon RX 6600, Apple M1 Pro/Max/Ultra or newer)
* **VRAM:** 4 GB+ dedicated VRAM
* **CPU:** Hexa-core processor or higher (Intel Core i5/i7, AMD Ryzen 5/7, or Apple M-Series)
* **RAM:** 16 GB System RAM
* **Display:** 1080p resolution (1920×1080)

---

## 2. Software & Runtime Environment

| Category | Requirement |
| :--- | :--- |
| **Operating System** | Windows 10/11, macOS 11.3+ (Big Sur or later), or modern Linux |
| **Web Browser** | Chromium-based browser (Chrome 113+, Edge 113+, Opera 99+) or Safari 18+ |
| **Local Host Runtime** | Python 3.x (to execute `server.py` and serve `.wgsl` files with `text/plain` MIME-types) |
| **Graphics API Drivers** | Vendor-updated drivers supporting **Direct3D 12** (Windows), **Metal** (macOS), or **Vulkan** (Linux/Windows) |

---
