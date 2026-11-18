
# AeroFlow MCP — Real-Time 3D Aerodynamics & Headless ANSYS Fluent Studio

**AeroFlow MCP** is an upload-driven external aerodynamics studio that bridges the gap between **sub-second preliminary airframe sizing** in the browser and **automated headless RANS CFD** in ANSYS Fluent.

Drop any raw `.stl`, `.obj`, or `.ply` aircraft or UAV mesh (tested up to $1.4\text{M}+$ triangles) directly into the viewport: AeroFlow automatically detects the airframe's coordinate axes, builds a 3D Signed-Distance Field (SDF), solves a 3D Vortex Lattice Method (VLM) + empirical drag build-up in **$<200\text{ ms}$**, and generates a ready-to-run **PyFluent / Model Context Protocol (MCP)** server script mapped to your exact CAD coordinates.

---

## Key Features

### 1. Instant In-Browser Aerodynamics Engine ($>1,000\times$ Faster Preliminary Sizing)
* **Zero-Prep Mesh Ingestion:** Parses Binary/ASCII `.stl`, Wavefront `.obj`, and `.ply` files at full triangle resolution in WebGL.
* **Automatic Principal-Axis Orientation:** Analyzes thickness distribution, planform mirror symmetry, and vertical tail fin extent to automatically align nose ($-X$), span ($Z$), and vertical ($+Y$) axes into the wind tunnel.
* **Exact 3D Voxel Signed-Distance Field (SDF):** Implements Felzenszwalb's linear-time 3D Euclidean Distance Transform ($\text{EDT}$) to voxelize the airframe, extract wetted surface area ($S_{\text{wet}}$), internal volume, and 40 spanwise airfoil stations.
* **Full-Envelope Aerodynamic Build-Up:**
  * **Lift & Pitching Moment ($C_L, C_M, x_{\text{CP}}, x_{\text{NP}}$):** Solved via a 3D horseshoe Vortex Lattice Method (VLM) with Prandtl–Glauert / DATCOM compressibility scaling.
  * **Induced Drag ($C_{Di}$):** Computed in the Trefftz plane from the shed vortex wake downwash distribution $w(z)$.
  * **Parasitic Drag ($C_{D0}$):** Schlichting compressible turbulent skin-friction correlation coupled with section thickness form factors ($t/c$).
  * **Compressibility & Wave Drag ($C_{Dw}$):** Korn critical Mach ($M_{\text{cr}}$) transonic drag divergence + Sears–Haack supersonic volume wave drag.
  * **High-Alpha Stall Departure:** Kirchhoff flow-separation blending across $\alpha \in [-6^\circ, +24^\circ]$.

### 2. GPU-Accelerated WebGL / GLSL Flow Visualization
* **Per-Pixel Surface Shaders:** Real-time surface Pressure Coefficient ($C_p$), skin friction ($C_f$), and procedural Line Integral Convolution (LIC) surface oil-flow streaklines rendered directly on multi-million-triangle meshes at $60\text{ FPS}$.
* **3D Biot–Savart Streamlines & Wingtip Vortices:** RK2 streamline integration through the 3D induced velocity field with $\nabla\text{SDF}$ wall-tangency enforcement so streamlines wrap cleanly around any uploaded geometry without clipping.
* **3D Spanwise Load & Downwash Curtains:** Toggleable 3D circulation ribbons comparing actual spanwise loading $c \cdot c_l / \bar{c}$ against an ideal elliptical distribution.

### 3. Automated Headless ANSYS Fluent Pipeline (`aero_mcp_server.py`)
* **Manifold Surface Wrapping for Dirty CAD:** Uses vectorized Marching Tetrahedra + 12-pass Taubin $\lambda/\mu$ smoothing to convert non-manifold, self-intersecting `.stl` files into watertight 2-manifold meshes under the ANSYS Student $1\text{M}$-face limit.
* **Automatic 3-Zone Wind Tunnel Generation:** Generates a multi-solid domain (`wall_aircraft`, `velocity_inlet`, `pressure_outlet`, `symmetry_tunnel`) and computes first-layer prism height $\Delta y_1$ from target wall $y^+$.
* **95% Setup Time Reduction:** Launches `ansys.fluent.core` (`PyFluent`) headlessly, executes the Watertight Geometry Poly-Hexcore workflow, converges a $k$-$\omega$ SST RANS solution in **$<2\text{ minutes}$**, and exports `.cas.h5`, `.dat.h5`, and force reports.

### 4. Deterministic 2-Page Engineering PDF Reports
* Built-in pure-JavaScript PDF 1.4 compiler that captures 4 orthographic/isometric WebGL views, polar curves, ISA atmospheric parameters, and AoA sweep tables into a standalone `.pdf` report with one click.

---

## Architecture Overview

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend UI & 3D Viewport** | React, Three.js, Custom GLSL Shaders, Tailwind CSS, Recharts | Full-screen Tactical HUD, interactive 3D wind tunnel, polar plots, and PDF report compiler |
| **In-Browser Physics Kernel** | Pure JavaScript (`Float32Array` / `Float64Array` LU Solver + 3D EDT) | Voxel SDF generation, planform extraction, 3D VLM solver, and RK2 Biot–Savart streamline tracer |
| **Agentic CFD Backend** | Python, `ansys-fluent-core` (`PyFluent`), `mcp` (`MCPServer`), FastAPI, NumPy | Marching-Tetrahedra manifold wrapper, headless Poly-Hexcore meshing, and $k$-$\omega$ SST RANS solver |
