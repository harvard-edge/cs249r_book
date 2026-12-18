# Lab 1: Forward Kinematics

**Status:** `draft`\
**Weeks:** 1–2\
**Reading:** *The Physical Body* (Part I)\
**Competencies:** `A1`\
**Due:** end of Week 2

---

## 1. Overview

**The physical question.** Given the angles of its joints, where is the robot's gripper and which way does it point, and can the microcontroller answer fast enough to track the arm while it moves?

**Purpose.** Every later lab commands the arm in terms of where the gripper should go, so the first thing a team needs is the map from joint angles to gripper pose. You build that map three times, each more general than the last: by trigonometry on a simplified model, with homogeneous transformations, and automatically from the robot's URDF description. You then generate C code from the URDF model, run it on the microcontroller, and compare what it computes with what a ruler measures.

**Comes in from:** nothing; this is the first lab.\
**Goes out to Lab 2:** the zero point of each motor (Deliverable 1.6), Script A, your end-effector pose sketch (Deliverable 1.8), and the generated `so101_fk.c` and `so101_fk.h`.

---

## 2. Learning Objectives

By the end of this lab, you will be able to:

- Derive the forward kinematic model of an N-DOF serial manipulator using Homogeneous Transformations.
- Formulate the coordinate transform matrices directly from a Unified Robot Description Format (URDF) file.
- Implement forward kinematics algorithms on an MCU to track real-time end-effector pose during physical robot actuation.

---

## 3. The Lab at a Glance

**Notebook:** [`lab_1_forward_kinematics/forward_kinematics.ipynb`](https://github.com/harvard-edge/cs249r_book/blob/dev/labs/vol4/labs/lab_1_forward_kinematics/forward_kinematics.ipynb)\
**Before you start:** SO-101 follower arm clamped to the bench, Arduino VENTUNO Q, Waveshare Bus Servo Adapter (A), a ruler, and the `physical_ai` conda environment ([`environment.yml`](https://github.com/harvard-edge/cs249r_book/blob/dev/labs/vol4/labs/environment.yml)). The standard bench is on the [Station Reference Card](station-reference.md).

| Part | Deliverable | What you do | Kind | Torque |
|:--------------------------|:---------:|:----------------------------------------|:----------:|:--------:|
| **A. Forward Kinematics by Trigonometry** | 1.1 | Write the forward kinematics of the 2D model | Derive | off |
| | 1.2 | Implement it and check it in an interactive simulation | Simulate | off |
| | 1.3 | Add the base yaw joint | Derive | off |
| | 1.4 | Implement and simulate the 3D model | Simulate | off |
| **B. Homogeneous Transformations and the URDF** | 1.5 | Rebuild the 2D model from homogeneous transformations | Derive | off |
| **C. Forward Kinematics on the MCU** | 1.6 | Measure each motor's zero point | Bench | off |
| | 1.7 | Print joint angles from the MCU | Code | off |
| | 1.8 | Print the end-effector pose from the MCU | Code | off |
| | 1.9 | Compare the computed position with a ruler measurement | Bench | off |
| | 1.10 | Explain the difference | Explain | off |

*Kind* is one of **Derive** (pen and paper), **Simulate** (notebook code), **Code** (MCU sketch), **Bench** (measurement on the arm), or **Explain** (written answer). The motors' torque stays off for the whole lab; you move the arm by hand.

---

## 4. What You Hand In

Submit the completed notebook. Staff check these items at the bench:

- [ ] **1.1, 1.3, 1.5:** the forward kinematics equations of the 2D and 3D models, and the homogeneous-transformation derivation that reproduces them.
- [ ] **1.2, 1.4:** simulations that move with the sliders and match your equations.
- [ ] **1.6:** the zero-point table for your arm.
- [ ] **1.7, 1.8:** a sketch that prints the joint angles and the end-effector pose while you move the arm.
- [ ] **1.9, 1.10:** the computed vs. measured table for the three target positions, and your explanation of the difference.

*Staff signs off `A1` on the team's [Competency Card](../curriculum/student-competencies.md).*

---

## 5. Reflection

TBD (staff)

<!-- STAFF: 3–5 numbered questions that connect the 1.9 measurements back to
     the reading, as in Lab 2. Use the same questions in the notebook's
     "Think About It" section. -->
