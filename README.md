# AIR 5058 · Dual-Arm Packing & Dynamic Avoidance (v3)

- **Core Code, Scene, Tests & Results**: [AIR5058_Dynamic/README.md](AIR5058_Dynamic/README.md)
- **Presentation Slides (English)**: [AIR5058_Slides.pptx](AIR5058_Slides.pptx)
- **Presentation Slides (Chinese)**: [AIR5058_Slides_Final_CN.pptx](AIR5058_Slides_Final_CN.pptx)

## Highlights
- 5 core Python modules (904 LOC): `scene.py`, `vision.py`, `kinematics.py`, `planner.py`, `controller.py`
- Non-periodic stochastic 3D probes, 2× tote pose randomization, 2σ covariance-inflated forecasting, ±64 mm adaptive MPC & `clear` escape
- 7/7 unit tests pass · 9/10 full pass (10/10 dock) · 1.60 mm median docking XY · 81.5 mm median lateral dodging span
