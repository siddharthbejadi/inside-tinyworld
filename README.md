# Inside TinyWorld

**Open the website: https://siddharthbejadi.github.io/inside-tinyworld/**

Also on Cloudflare: https://inside-tinyworld.pages.dev (blocked on some university networks; use the GitHub link there).

Inside TinyWorld is an interactive page about **SHARANG**, a 46 cm two-legged robot, and **TinyWorld**, the small robot brain (196 kB) that runs on the robot's own chip. The robot on the page is a live physics copy of the real one, driven by the exact numbers stored on its chip. You can push it, pull it, make it walk, and watch its brain think, all in your browser. Nothing to install.

## Getting started

1. Open the link in Chrome, Edge or Firefox, on a computer or a phone.
2. Wait about 10 seconds while the physics engine loads. The robot appears and stands, and the badge at the top left says **"TinyWorld E19 is in control"**.
3. Follow the **7 steps** on the left (Start, Robot, 20 ms, Brain, Falls, Learn, Real robot) with **Next ›** and **‹ Previous**. Each step tells a short part of the story and has a **Try this** box with one thing to do and what to watch.

Coloured words in the text match parts of the brain diagram. Point at one to light it up and see what it means. Open **For engineers** under any step for the technical details.

## Playing with the robot

The control bar under the robot works at any time:

| Control | What it does |
|---|---|
| **Skill**: Stand, Sit, Walk, Left leg, Right leg | Changes what the robot does. When you press Walk it stands still for 3 s first, as the real robot does. |
| **Push** ↑ ↓ ← → | Gives the robot a shove in that direction. |
| **Rope** slider (0–8 N) | Pulls the robot with a steady force. It holds about 3 N and topples at 4 N. |
| **Walk** menu | Picks which walking network is used: the robot's own walk (V41S), low steps, or quick 1.2 s steps. The last two were trained in simulation only. |
| **Speed**: 1×, ½×, ¼× | Slow motion, handy for following one step or a fall. |
| **Reset** / **Pause** | Starts over, or freezes the robot. |

With the mouse you can also **drag the robot's body** to pull it by hand, **drag the floor** to turn the view, and **scroll** to zoom.

## Reading what you see

- **Tilt, Fall head, Imagined risk** (top left of the robot): how far it leans, and its two fall alarms. Pull hard and watch the red and pink bars climb *before* it falls.
- **Feet and motors** (top right): how the weight is split between the feet, the pressure point under each sole, and how hard each motor is working. The red line is the 60% limit.
- **The diagram** below the robot is TinyWorld's brain working live: sensors → encoder → memory → latent state → actor → motor commands, plus the fall head and imagination. Point at any square for its exact value. Switch between **change** and **value** to see movement or raw numbers.
- **What just happened**: every push, pull or skill change is listed with a short explanation. **Click a time** to replay that moment with a slider, then press **Back to live**.

## Good things to try

- Step 1: **Sit down**, then **Stand up**.
- Step 2: **Pull with a 3 N rope** and watch the weight move between the feet.
- Step 5: **Slow motion**, then **Pull hard (6 N)**. The alarms go off before the fall. Then click the event to replay it.
- Step 7: **Play the log** to see the real robot's run, recorded on its chip on 19 November 2026.

## Good to know

- If a message says the physics engine could not start, your browser blocked WebAssembly (some school or work computers do). The page then replays a recorded run. Try another browser.
- Do not open `index.html` by double-clicking: the browser blocks the data files. To run it locally, start a small server in this folder, for example `py -m http.server 8000`, then open http://localhost:8000.
- The page has no cookies, no tracking and no forms. It loads three.js from cdnjs and a font from Google Fonts.

## What is in this repository

The website only: plain static files, no build step.

- `index.html`, `favicon.svg`: the page
- `js/`: the page's code (simulation, diagram, 3D view, real-robot replay)
- `vendor/`: the MuJoCo physics engine compiled to WebAssembly
- `data/`: TinyWorld's int8 weights, the robot model, the walking networks and recordings

Code, models and training data for TinyWorld itself: [TinyWorld_World-Model_on_MCU](https://github.com/siddharthbejadi/TinyWorld_World-Model_on_MCU).
