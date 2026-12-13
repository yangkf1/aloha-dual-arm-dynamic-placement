# Provenance and limitations

This is a private, AI-assisted engineering and reproducibility archive. It has no certification for direct coursework submission. Consult the course rules on authorship and AI use. No claim about a student's contribution is made.

The project builds on the user's ALOHA-Transfer materials, the local ALOHA controller repository, and the added packing and evaluation modules. The Carry-Lab receiver geometry is read from the included scene.xml. Viewer equipment and lighting differ from the original scene. Only the logged simulated bench was evaluated.

The upstream ALOHA MJCF and its assets are preserved under aloha_code/baseline/transfer_project/ALOHA, including the Trossen Robotics BSD-3-Clause license, README and attribution to the ALOHA 2 Team (2024). Refer to the [project](https://aloha-2.github.io/) and that license for details. Rights in the other supplied materials remain with their respective owners.

The local Windows dependency bundle contains the original unmodified wheels. Their package metadata, license texts, notices and terms remain within each wheel. Inspect with a ZIP reader or pip show after installation. Some packages include third-party shared libraries with additional notices. No license is granted here on behalf of those projects. Use the version and checksum locks for independent installation if redistribution of third-party packages is unsuitable.

The original XML and baseline modules contain historical assets and code paths. Videos and logged states in the evidence directory are for review, supplied separately from the code paths that generate actions. Historical summary.json files under baseline are included because the inherited scenario manifest reads legacy case metadata from them. The experiment starts from model and scenario files. The run-time policy requires no external agent, recorded command sequence or network access. A GPU context or another working MuJoCo rendering backend is required even when video export is disabled because perception uses real RGB-D renders in simulation.

The ALOHA model README uses the existing full URL for the external ViperX derivation reference, so the link works outside the upstream repository. The simulator model and license are unchanged.
