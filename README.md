# Stefano Roy Bisignano

**AI Systems Engineer | Computer Vision, Robotics & Physical AI**  
Zurich, Switzerland · Available from April 2027  
[Email](mailto:bisiwork01@gmail.com) · [LinkedIn](https://www.linkedin.com/in/stefano-roy-bisignano-9100291b2/) · [GitHub](https://github.com/Blackhand01)

I build AI systems that work with real sensors and hardware. At Wingtra, that meant benchmarking depth estimation, debugging camera electronics and turning aerial imagery from a test flight into a textured 3D map.

## Three projects to start with

| Project | What you can inspect |
|---|---|
| [Edge-VLA-Micro](https://github.com/Blackhand01/Edge-VLA-Micro) | Edge inference on Jetson, latency measurements and the checks that gate PX4 commands |
| [Spine2Space](https://github.com/Blackhand01/SynthoSpine-DRR) | Sparse-view 3D reconstruction, patient-level dataset splits and surface error |
| [Humanoid Motion Diffusion](https://github.com/Blackhand01/Humanoid-Motion-Diffusion) | Audio-conditioned motion generation and checks for smoothness, joint limits and self-collision |

## Engineering experience

### Wingtra AG · Generalist Engineering Intern, Drones & Applied AI
**Zurich, Switzerland · September 2026 – February 2027**

I joined a small research and development team reporting to the CTO and later worked on system reliability.

- **3D perception.** Built a Python benchmark for two neural depth estimation pipelines. I projected LiDAR measurements into calibrated fisheye images and evaluated both pipelines against the same reference pixels across four KITTI-360 scenes.
- **Aerial mapping.** Integrated a five-camera payload with the drone's software and tested image acquisition on the bench and in flight. To investigate missing captures, I matched trigger requests and exposure events against the images on disk. I processed the aerial imagery in Metashape to produce an orthomosaic and a textured 3D model.
- **Embedded systems and electronics.** Modified camera controller firmware and onboard software in C/C++. I soldered prototype wiring, measured trigger timing with a logic analyser and tested shielding while monitoring satellite navigation reception.
- **Mechanical prototyping.** Built an interactive 3D tool to compare layouts for a mobile drone test station. I used it to check clearances and simulate drone removal before fabrication.

### Simplex Rapid · ML Engineer, promoted to Technical Lead in May 2025
**Milan, Italy · May 2024 – October 2025 · Part-time**

- **Technical drawings.** Built a vision and language pipeline that extracted manufacturing parameters from drawings. Checked individual values and sent uncertain fields to operators for review.
- **Multilingual processing.** Developed a translation pipeline across 20 languages. About 53% of items required no manual intervention. Estimated language processing costs fell by 76%.
- **Internal assistants.** Migrated assistants to the Responses API with tool calling and tracing so that failures could be investigated across individual calls.

### Sentric · Junior AI Engineer Intern
**Reggio Emilia, Italy · November 2023 – February 2024**

Built backend data pipelines and integrated language models to clean and structure e-commerce records.

## Selected experiments

### [Edge-VLA-Micro](https://github.com/Blackhand01/Edge-VLA-Micro) · 2026

A Mac handled speech recognition and camera input. A Jetson Orin Nano ran SmolVLM on CUDA. Deterministic checks on the proposed action, target and vehicle state controlled which commands reached PX4 via MAVSDK.

In the distributed prototype, speech recognition took about 11.16 seconds and visual inference averaged 4.04 seconds. Those measurements identify the first stages to optimise. They do not establish real-time control performance.

### [Spine2Space](https://github.com/Blackhand01/SynthoSpine-DRR) · 2026

I generated four synthetic radiographic views per vertebra from computed tomography scans and reconstructed a 64 × 64 × 64 occupancy grid. I separated patients across splits and exported meshes for inspection.

| Dataset size | Best held-out voxel F1 | Average symmetric surface distance | 95th percentile Hausdorff distance |
|---|---:|---:|---:|
| 20 scan and mask pairs | 0.1513 | 9.37 mm | 19.84 mm |
| 50 scan and mask pairs | 0.5992 | 3.45 mm | 9.13 mm |

These are prototype results on a small dataset with synthetic views. Clinical performance has not been evaluated.

### [Humanoid Motion Diffusion](https://github.com/Blackhand01/Humanoid-Motion-Diffusion) · 2026

Trained an audio-conditioned diffusion transformer on 24-joint human poses. Evaluated smoothness, joint limits and collision risk in generated sequences. The evaluation covers motion clips, not deployment on a physical humanoid.

### [3D Affordance Highlighting](https://github.com/Blackhand01/Affordance_Highlighting_Project_2024) · 2025

Used language prompts to identify functional regions of 3D objects without task-specific training.

### Computational pathology · 2026

Studied self-supervised learning with vision transformers for renal tumour classification from whole-slide images. Received 30/30 with honours in Machine Learning in Applications. Code and data are private.

## Robotics and hackathon projects

- [Embedded vision benchmarks](https://github.com/Blackhand01/embedded-vision-tradeoffs-m7) · Compared accuracy, latency, activation memory and flash use on Arduino Nicla Vision.
- [Maritime swarm](https://github.com/MatiasSalaris/maritime_task_4/tree/demo) · Worked on coordination and failure recovery for aerial and surface vehicles with incomplete observations.
- [Multi-Agent Advisor](https://github.com/Blackhand01/ZurichHackathon2025) · Co-built an intent classifier with a second model checking its decisions and a human handoff for disagreements.
- [MuseINO](https://github.com/Blackhand01/TinyHack2025) · Built a device that estimated dwell time locally without saving video in a 32-hour hackathon.
- [OnlyFly](https://github.com/Blackhand01/HackUPC-Spring2025) · Matched home exchange preferences and compared trip costs. Fourth place at HackUPC 2025.
- [PostGenius](https://github.com/Blackhand01/PostGenius) · Used retrieval to ground generated social posts in news articles. Seventh place at GenAI.Works 2024.

## Education and tools

**Politecnico di Torino** · Master's in Artificial Intelligence and Data Analytics, April 2027 (degree in progress) · BSc in Computer Engineering, 2024.

- **Software and ML** · Python, C/C++, PyTorch, CUDA, OpenCV, FastAPI, Docker, Git.
- **Robotics** · NVIDIA Jetson, Arduino Nicla Vision, ROS 2, PX4, MAVSDK.
- **Languages** · Italian (native), English (fluent), German and Spanish (basic).

## A little about me

After a difficult first year at Politecnico di Torino, I rebuilt how I studied and passed seven engineering exams in three months. At Wingtra I started *Beyond the Job Title*, a series of conversations about the paths my colleagues took into engineering.

Outside work, I surf and ski freestyle.
