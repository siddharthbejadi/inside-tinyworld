# Inside TinyWorld

**Live demo: https://siddharthbejadi.github.io/inside-tinyworld/**

An interactive look inside **TinyWorld**, a 196 kB robot brain that runs on the microcontroller of **SHARANG**, a 46 cm two-legged robot. The page runs a physics copy of the robot in your browser, driven by the exact int8 weights stored on its chip, and draws the brain's internal state live.

---

## The control loop

Every **20 ms** (50 times a second) the same loop runs:

```mermaid
flowchart LR
    S[Sensors<br/>66 numbers] --> B[TinyWorld<br/>1.45 ms]
    B --> F[S-curve filter]
    F --> M[10 servos]
    M --> P[Robot moves]
    P --> S
```

| | |
|---|---|
| Thinking time | 1.45 ms per step on the STM32N6 (600 MHz) |
| Whole tick, with forecasting | 9.51 ms of the 20 ms budget |
| Motor command | joint target = base pose + 0.3 × command |

The servos answer late, by up to **0.23 s**, so the brain was trained against a model of the real motors and keeps a memory of what it asked for.

---

## The architecture

TinyWorld has five parts, grouped into a **world model** (what is happening) and **policy and risk** (what to do, and how dangerous it is).

```mermaid
flowchart LR
    subgraph WM[World model]
        E[Encoder<br/>66 → 64] --> MEM[Memory<br/>128 numbers, GRU]
        MEM --> L[Latent state<br/>16 slots × 8 options]
    end
    subgraph PR[Policy and risk]
        A[Actor<br/>10 joint commands]
        FH[Fall head<br/>chance of a fall]
    end
    S[Sensors<br/>66 numbers] --> E
    L --> A
    L --> FH
    MEM --> A
    MEM --> FH
    E --> A
    E --> FH
    MEM -. runs 25 ticks ahead .-> IM[Imagination<br/>imagined risk]
```

| Part | What it does | Size |
|---|---|---|
| **Sensors** | Which way is down, how fast it turns, each joint's angle and speed | 66 numbers |
| **Encoder** | Squeezes the sensors into a summary (3 layers: symlog → Linear, RMSNorm, SiLU) | 64 numbers |
| **Memory** | Carried from tick to tick, so it knows what just happened. A GRU split into 4 blocks of 32 | 128 numbers |
| **Latent state** | A short code for the current situation: 16 groups, each picking 1 of 8 classes | 16 × 8 |
| **Actor** | Reads latent + memory + summary (320 numbers) through 3 layers of 64 and outputs the motor targets | 10 commands |
| **Fall head** | Reads the same 320 numbers and gives the chance of a fall in the next 0.5 s | 1 number |
| **Imagination** | Runs the memory forward 25 ticks (0.5 s) without sensors and adds up the danger | 1 number |

**On the chip:** 178,304 int8 weights and 4,396 scales in 21 layers, **195,888 bytes** in total.

### Two fall alarms

- **Fall head**: answers at once. In a 6 N pull test it passed 50% **0.26 s** before the fall.
- **Imagination**: looks ahead, 5 imagined steps per tick, so a new forecast every 0.1 s. It passed 50% **0.12 s** before the fall.

Honest result: in simulation the fall head ranked falls better (ROC-AUC 0.989–0.992 against 0.902–0.942), and acting on either alarm was no better than a simple tilt rule.

---

## Reading the diagram on the page

The diagram under the robot is this architecture, computed live:

```
Sensors → Encoder → Memory → Latent state → Actor → Joint commands
                       │                      └──→ Fall head
                       └──→ Imagination
```

- **Each square** is one real number. Point at it to see the exact, unsmoothed value.
- **change / value** toggle: *change* colours each number by how far it moved from its own 1 s average, so a steady stance looks calm and a push stands out. *value* shows the numbers themselves.
- **Moving dots on the wires** show the direction of the data only. The real pass takes 1.45 ms.
- **Magnifier** on a block opens its real int8 weights. Point at a row to see the sum it computes.
- The diagram smooths over about 0.4 s of robot time so the rhythm stays readable.
- **Coloured words** in the story text match the blocks: point at one to light it up.

---

## How it was trained

| Step | What happened | Result |
|---|---|---|
| **1. Teach** | A teacher network learned corrections on a scripted gait with reinforcement learning in MuJoCo, against a servo model fitted to real logs | 6–44× calmer standing on the real robot |
| **2. Distil** | TinyWorld learned from the teacher, *control first*: imitation, then world-model heads, then a gated fine-tune | 0 / 144 simulated falls (20 and 65 when trained all at once) |
| **3. Compile** | Shrunk to per-row int8 and written out as C (`wm_step.c`), checked against PyTorch | 195,888 bytes |
| **4. Test** | Hardware-in-the-loop on an STM32G474, then the real robot on its STM32N6 | 7,200 HIL steps, 0 falls |

**On the real robot (19 November 2026):** running from its own chip, TinyWorld stood the robot for 40 s, sat, held the sit for 7.9 s and stood back up in 1.2 s. Walking on the real robot from the chip is not done yet. When it walks, a teacher network sets the motors while TinyWorld keeps forecasting.

---

## Using the page

Wait about 10 seconds for the robot to stand, then follow the 7 steps on the left. Under the robot: **Skill** (Stand, Sit, Walk, one leg), **Push** arrows, a **Rope** slider, **Speed** for slow motion, and **Reset**. Drag the robot to pull it, drag the floor to turn the view. Click a time in the event list to replay a moment.

## This repository

Static files only, no build step: `index.html`, `js/` (simulation, diagram, 3D view), `vendor/` (MuJoCo in WebAssembly) and `data/` (weights, robot model, recordings).
