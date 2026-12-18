# Lab 3: Inverse Kinematics

**Status:** `draft`\
**Weeks:** 3–4\
**Reading:** *Trajectory Planning* (Part III)\
**Competencies:** `A1`\
**Due:** end of Week 4

---

## 1. Overview

**The physical question.** Given a pose you want the gripper to reach, which joint angles get it there, and how close does the real arm come?

**Purpose.** Lab 2 moved the arm one joint angle at a time, but tasks are stated in terms of where the gripper should be. Inverting forward kinematics is harder than computing it, because a target may have no solution or several, and near some poses the arm loses a direction of motion. You first solve the simplified model in closed form and map where it can reach, then derive the Jacobian and see where it becomes singular. You then build a damped-least-squares solver from the robot's URDF and generate C code for it. The solver runs on the microcontroller behind the Lab 2 governor, where you measure how its accuracy and computation time change with the number of iterations.

**Comes in from Lab 2:** the joint limits (Deliverable 2.3) and the position-control sketch with the governor (Deliverable 2.4), plus the URDF and `so101_fk.c` / `so101_fk.h` from Lab 1.\
**Goes out to later labs:** the generated inverse kinematics solver (`so101_ik.c`, `so101_ik.h`) and the Cartesian control sketch (Deliverable 3.4).

---

## 2. Learning Objectives

By the end of this lab, you will be able to:

- Derive the closed-form inverse kinematics of a planar three-link arm by decoupling the wrist, and explain why the problem can have no solution or multiple solutions (elbow-up and elbow-down).
- Determine the reachable workspace of the planar model and the range of end-effector orientations for which a target remains reachable.
- Derive the Jacobian of the planar model, make it square by adding an orientation constraint, and identify its singularities from the determinant.
- Compare methods for inverting the Jacobian (transpose, Moore–Penrose pseudoinverse, damped least squares) and explain how damping keeps the solution stable near singularities.
- Build a numerical damped-least-squares inverse kinematics solver from the robot's URDF using Pinocchio and CasADi, with exact symbolic Jacobians, joint limits, and weighted position and orientation errors.
- Generate embedded C code for the solver and deploy it to a microcontroller, behind the safety governor of Lab 2, to drive the physical arm to end-effector poses in real time.
- Evaluate the solver on the physical arm by separating the error predicted by the solver from the measured error, and analyze the trade-off between number of iterations, accuracy, and computation time.

---

## 3. The Lab at a Glance

**Notebook:** [`lab_3_inverse_kinematics/inverse_kinematics.ipynb`](https://github.com/harvard-edge/cs249r_book/blob/dev/labs/vol4/labs/lab_3_inverse_kinematics/inverse_kinematics.ipynb)\
**Before you start:** the Lab 1 bench, the Lab 1 and Lab 2 files listed above, and Lab 1's notebook run at least once so the URDF has been downloaded. The standard bench is on the [Station Reference Card](station-reference.md).

| Part | Deliverable | What you do | Kind | Torque |
|:--------------------------|:---------:|:----------------------------------------|:----------:|:--------:|
| **A. Closed-Form Inverse Kinematics** | 3.1 | Solve the 2D model for its joint angles | Derive | off |
| **B. The Jacobian** | 3.2 | Compute the Jacobian of the 2D model | Derive | off |
| | 3.3 | Make it square and find its singularities | Derive | off |
| **C. A Numerical Solver on the MCU** | 3.4 | Drive the arm to a typed pose with the generated solver | Code | **on** |
| **D. Accuracy and Iterations** | 3.5 | Measure the error of a one-step solver on the arm | Bench | **on** |
| | 3.6 | Explain the error | Explain | off |
| | 3.7 | Add iterations to the solver | Simulate | off |
| | 3.8 | Measure the error again | Bench | **on** |
| | 3.9 | Explain the change | Explain | off |

*Kind* is one of **Derive** (pen and paper), **Simulate** (notebook code), **Code** (MCU sketch), **Bench** (measurement on the arm), or **Explain** (written answer).

> **Safety.** Deliverables 3.4, 3.5, and 3.8 drive the arm with torque on. Each pose command moves the joints as fast as the servos allow, so use the small steps of the test sequences and keep a hand near the arm. The governor still halts on any input it does not understand.

---

## 4. What You Hand In

Submit the completed notebook. Staff check these items at the bench:

- [ ] **3.1:** the closed-form joint angles of the 2D model, with the elbow-up and elbow-down branches.
- [ ] **3.2, 3.3:** the Jacobian of the 2D model, its square form, and the determinant that locates its singularities.
- [ ] **3.4:** a sketch that drives the arm to a pose typed in the terminal and prints the predicted errors and the solver time.
- [ ] **3.5, 3.6:** the error table for the one-step solver and your explanation of it.
- [ ] **3.7, 3.8, 3.9:** your iterated solver, its error table, and your explanation of what changed.

*Staff signs off the workspace and singularity part of `A1` on the team's [Competency Card](../curriculum/student-competencies.md).*

---

## 5. Reflection

TBD (staff)

<!-- STAFF: 3–5 numbered questions, as in Lab 2. Use the same questions in
     the notebook's "Think About It" section. -->
