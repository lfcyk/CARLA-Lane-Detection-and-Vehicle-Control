# Algorithms for Automated Driving

Implementation of fundamental autonomous-driving algorithms using **Python** and the **CARLA simulator**, based on the *Algorithms for Automated Driving* course by Thomas Fermi.

The project covers the core components of an autonomous-driving pipeline, from camera perception and coordinate transformations to vehicle modeling and feedback control.

## 🚗 Overview

This project explores and implements algorithms commonly used in autonomous-driving systems:

**Perception → Coordinate Transformation → Vehicle Modeling → Control → Simulation**

The implementations were tested and visualized using the CARLA autonomous-driving simulator.

## 🧠 Topics Covered

### Camera & Perception

* Camera calibration
* Intrinsic and extrinsic camera parameters
* Coordinate transformations
* Image-to-world coordinate conversion
* Lane detection
* Deep-learning-based lane detection

### Vehicle Modeling

* Kinematic bicycle model
* Vehicle state representation
* Vehicle motion and steering relationships

### Vehicle Control

* PID control
* Longitudinal and lateral control
* Pure Pursuit
* Trajectory tracking
* Controller parameter tuning

### CARLA Simulation

* Sensor data processing
* Vehicle control through CARLA
* Autonomous lane following
* Visualization and evaluation of vehicle behavior

## 🛠️ Technologies

* **Python**
* **CARLA**
* **PyTorch**
* **NumPy**
* **OpenCV**
* **Matplotlib**
* **Jupyter Notebook**

## 📁 Repository Structure

```text
.
├── notebooks/          # Jupyter notebooks and experiments
├── src/                # Algorithm implementations
├── results/            # Plots and experiment results
├── media/              # Simulation screenshots/GIFs
├── requirements.txt
└── README.md
```

## 📊 Results

### Lane Detection
A MobileNetV3 segmentation network labels each pixel as background, left boundary or right boundary. Using the camera's intrinsics and its pose relative to the road, the lane pixels are mapped onto the road plane (inverse perspective mapping), and a weighted cubic polynomial y(x) is fitted to each boundary.

![lane detection](results/lane_detection/lane_detection.png)

On the Town04 validation frame, the fitted boundaries are within about 2 cm of the ground truth on average between 3 m and 40 m ahead.

* Camera geometry and inverse perspective mapping: `course/code/exercises/lane_detection/camera_geometry.py`
* Segmentation training: `course/code/exercises/lane_detection/lane_segmentation.ipynb`
* Detector (segmentation → polynomial fit): `course/code/exercises/lane_detection/lane_detector.py`

### Test Target Point
<img width="544" height="450" alt="test_target_point" src="https://github.com/user-attachments/assets/62f98ed4-081b-4f5c-8b21-0c99fa175ba6" />
<img width="580" height="452" alt="test_geometry" src="https://github.com/user-attachments/assets/a4bb4c7f-8180-4763-83e5-c55d832b9dc7" />

### Pure Pursuit
<img width="1466" height="652" alt="control" src="https://github.com/user-attachments/assets/4c328a96-0c48-41e6-8109-b22994131a0e" />

### PID Control


## 🔬 Key Takeaways

Through this project, I gained practical experience with:

* Translating mathematical models into executable vehicle-control algorithms
* Working with coordinate frames used in autonomous-driving systems
* Processing camera and sensor data
* Designing and tuning feedback controllers
* Evaluating autonomous-driving algorithms in simulation
* Integrating perception and control components within CARLA

## 📚 Course

This project is based on:

**Algorithms for Automated Driving — Thomas Fermi**

https://thomasfermi.github.io/Algorithms-for-Automated-Driving/

The original course material and repository are credited to Thomas Fermi. This repository contains my implementations, experiments, and results from working through the course.

## 📌 Disclaimer

This repository is primarily a learning and educational project. The implementations follow the structure and exercises provided by the original course.
