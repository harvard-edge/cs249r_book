# Lab 2: The Safety Governor

**Status:** `draft`\
**Weeks:** 2–3\
**Reading:** *Safety Enforcement* (Part III)\
**Competencies:** `D1`, `D2`\
**Due:** end of Week 3

---

## 1. Overview

**The physical question.** What must the robot be able to detect, and how must it react, before it is safe to let it move?

**Purpose.** In Lab 1 the arm only reported where it was. Here it moves for the first time, and a moving arm can stall against an obstacle, overheat, or lose a servo on the bus. You first teach the microcontroller to watch every servo's temperature, current, and replies, then build a latching two-state governor that halts the arm when any servo leaves its safe range. Only after the robot can detect faults and knows its own joint limits do you enable torque and command joint angles.

**Comes in from Lab 1:** the zero points (Deliverable 1.6), Script A, your end-effector pose sketch (Deliverable 1.8), and the generated `so101_fk.c` and `so101_fk.h`.\
**Goes out to Lab 3:** the joint limits of your arm (Deliverable 2.3) and the position-control sketch with the governor (Deliverable 2.4), which Lab 3 extends with inverse kinematics.

---

## 2. Learning Objectives

By the end of this lab, you will be able to:

- Read and write motor registers over the serial bus protocol.
- Monitor motor temperature and current draw, and detect motors that stop responding.
- Implement a safety governor: a latching finite state machine that halts the robot when a servo leaves its safe operating range.
- Measure the range of motion of each joint and clamp commanded targets to it.
- Enable torque safely and drive the motors using position control.

---

## 3. The Lab at a Glance

**Notebook:** [`lab_2_safety_governor/safety_governor.ipynb`](https://github.com/harvard-edge/cs249r_book/blob/dev/labs/vol4/labs/lab_2_safety_governor/safety_governor.ipynb)\
**Before you start:** the Lab 1 bench and the Lab 1 files listed above. The standard bench is on the [Station Reference Card](station-reference.md).

| Part | Deliverable | What you build | Kind | Torque |
|:--------------------------|:---------:|:----------------------------------------|:----------:|:--------:|
| **A. Monitoring the Servos** | 2.1 | Telemetry: temperature and current of every servo | Code | off |
| **B. The Safety Governor** | 2.2 | Safety governor: a two-state FSM that detects faults | Code | off |
| **C. Moving the Motors Safely** | 2.3 | Joint limits: the range of motion of each joint | Bench | off |
| | 2.4 | Position control with the safety governor active | Code, Bench | **on** |

*Kind* is one of **Derive** (pen and paper), **Simulate** (notebook code), **Code** (MCU sketch), **Bench** (measurement on the arm), or **Explain** (written answer).

> **Safety.** Deliverable 2.4 enables torque for the first time. When the governor halts, torque is removed and the arm falls under gravity, so keep a hand near the arm whenever the program is running.

---

## 4. What You Hand In

Submit the completed notebook. Staff check these items at the bench:

- [ ] **2.1:** a sketch that prints the temperature and current of every servo alongside the pose from Lab 1.
- [ ] **2.2:** the governor halting the robot, with the reason printed, when a servo cable is unplugged.
- [ ] **2.3:** the joint-limit table for your arm.
- [ ] **2.4:** the full test sequence run on the arm, from the starting pose to typing `halt`.

*Staff signs off `D1` and `D2` on the team's [Competency Card](../curriculum/student-competencies.md).*

---

## 5. Reflection

1. Our halt state removes the torque, and the arm falls. Can you think of situations where this is the wrong reaction? What could a real robot do instead (hold its position, perform a controlled descent, engage mechanical brakes)?
2. Were you able to trip the governor by pushing the arm in step 3 of the test sequence? What does this tell you about using 2700 mA as a threshold? What value would you choose, and how would you choose it?
3. HALT is latching: a fault that clears by itself does not bring the robot back to normal operation. Why is this a good idea? What would a safe procedure to resume operation look like?
4. What happens if the MCU crashes or is disconnected while the robot is in the normal state? Which safety layer is still active then?
5. The limits of Deliverable 2.3 are the joints' mechanical end stops. What happens if you command a joint exactly to its limit and keep it there?
