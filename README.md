# Airfoil Finder

Type an airfoil's name and see it right away, on your phone or computer. Python only, built with [Flet](https://flet.dev).

## What it does

- **Project wizard** (first tab): pick what you're making (glider, drone or RC plane, wind turbine blade, propeller, fan, race car wing, duct or diffuser ring), type a few numbers (mass, span, wing area and speed, or diameter, rpm and wind speed), and get the best 3 airfoils with a plain reason each. `designer.py` works out the Reynolds number (and for wings the lift coefficient the wing needs), interpolates every airfoil's lift and drag to that Reynolds number, and scores it at that working point: lift-to-drag at the needed lift and stall speed for wings, best lift-to-drag and design lift for blades, downforce or turning for little drag for race car wings and ducts.
  - **Build rules:** 3D printed, hot-wire foam, wood ribs, moulded composite or bent sheet, each with a minimum thickness in % and in mm and, for printing and foam, no hollow underside.
  - **Air conditions:** altitude and temperature set the air density and viscosity (standard atmosphere, Sutherland's law), so the Reynolds number and the lift the wing needs follow.
  - **Make it:** sends the winner to the Build tab sized for the project (a tapered wing with washout, an optimum wind turbine blade, a propeller twisted to its flow angle, a race car wing at its working angle, or a ring).
  - **Fine-tune:** moves the winner's 16 CST weights to raise the project's own score at its exact Reynolds number, keeping the build rules.
  - **Saved projects:** keep, reopen and delete projects with their inputs and top airfoil.
- **Search** 3,882 airfoils: 2,174 from the UIUC Airfoil Coordinates Database (as bundled with AeroSandbox) and 1,708 NACA 4- and 5-digit airfoils generated from the NACA equations (`tools/generate_naca.py`), or list them all sorted by max lift, lift-to-drag, drag or stall angle.
- **Fixed points:** every airfoil is also stored at the same 201 points (101 cosine-spaced stations per surface, chord 0 to 1) plus 18 Kulfan (CST) shape numbers.
- **Size:** set the real chord length in mm, cm, m or inches and the max thickness in the same unit (the thickness moves the Thickness shape slider, so lift and drag follow). The drawing shows the chord and thickness, the Shape tab copies coordinates at real size, and the Build tab's root chord stays in step with it (the tip keeps its taper).
- **Angle of attack:** a slider tilts the airfoil from -10° to +25° about the quarter chord.
- **Lift and drag:** NeuralFoil curves at 7 Reynolds numbers (50,000 to 10,000,000), with stall angle, max lift, best lift-to-drag, minimum drag, zero-lift angle, lift slope and a rough 0° to 90° drag curve.
- **Flap:** add a plain flap at any hinge position (50% to 90% of the chord) and angle (-20° to +30°); the drawing, lift, drag and pressure all follow (same method as AeroSandbox's `add_control_surface`).
- **Pressure along the surface:** -Cp along the upper and lower surface at the slider's angle, from NeuralFoil's surface speeds.
- **Flow view:** streamlines around the airfoil at the slider's angle, coloured by air speed, with the stagnation point, the pressure along both surfaces (NeuralFoil's dashed on top for comparison), lift, zero-lift angle, lift slope, moment and thin-airfoil theory. `flow.py` is a 2D panel method (linear-strength vortex panels with a constant stream function on the surface and the Kutta condition, the same inviscid core as XFOIL), solved on the phone in a fraction of a second. It is frictionless: no drag, no stall.
- **Compare:** pick a second airfoil to see its outline dashed on the drawing, its curve on every chart and its key values side by side.
- **Build:** turn the airfoil on screen into a wing, a blade or a whole rotor, or an airfoil-shaped diffuser ring. Set lengths, chords, sweep, dihedral, twist (or the Betz-optimum chord and twist for a wind turbine), a different tip airfoil, and the material, solid or hollow. See mass, lift, rpm and a rough root stress check, then save or share it as an STL mesh, SolidWorks XYZ curves or a station table.
- **Turbine power curve:** for blades, a blade element momentum (BEM) calculation (`rotor.py`) uses the airfoil's own lift and drag at each section's Reynolds number, with tip and hub losses, to give power, thrust, Cp against tip speed ratio and power against wind speed at a fixed rpm.
- **Morphing:** blend two airfoils (by their shape numbers or point by point), see the 10 most similar airfoils, drag points by hand, and save or copy the result as a `.dat` file. Lift and drag for new shapes are worked out on the phone.
  - **Blend sweep:** a chart of max lift, stall angle, best lift-to-drag, lowest drag or thickness from 0% to 100% of the blend; tap it to jump to a blend.
  - **Find a blend:** give one target or several (max lift, stall angle, best lift-to-drag, lowest drag, thickness) and get the closest blend.
  - **Shape sliders:** thickness, camber, camber position, nose roundness and trailing-edge thickness, on top of any shape.
  - **Smoothing and undo** for hand edits and every other change in the Morph tab.
  - **Best shape finder:** search all stored airfoils for the best lift-to-drag, max lift or lowest drag within your limits (thickness, max lift, stall angle), or let the app reshape the airfoil on screen by a pattern search over its 16 CST weights, keeping to shapes NeuralFoil is sure about.

## Run it

    pip install flet numpy
    python main.py            # desktop window
    python main.py --web      # in your browser
    python main.py --phone    # open on a phone on the same Wi-Fi

The Android APK is built by GitHub Actions on every push (`.github/workflows/build-apk.yml`); download it from the run's Artifacts.

## Data files

| File | What it holds |
| --- | --- |
| `airfoils.json` | Original coordinates and basic geometry for each airfoil |
| `aero.bin` | Fixed-point shapes, CST numbers and lift/drag curves, one record per airfoil (float16) |
| `aero_index.json` | Reynolds numbers, angles, key values for every airfoil |
| `nf_large.json` | NeuralFoil's "large" network weights, used on the phone for morphed shapes and the pressure chart |
| `wind_tunnel_check.json` | Summary of the wind tunnel check (see below) |

Rebuild `aero.bin` and `aero_index.json` with `python tools/build_aero_data.py` (needs `numpy aerosandbox neuralfoil`). `tools/export_nf_weights.py` adds the surface-speed outputs to `nf_large.json`.

## Accuracy

Lift and drag come from [NeuralFoil](https://pypi.org/project/NeuralFoil/), a neural network trained on XFOIL, for smooth air (Ncrit 9). Like XFOIL, it tends to put max lift and the stall angle high compared with wind tunnel tests. `tools/check_wind_tunnel.py` compares it with Abbott & von Doenhoff's smooth NACA data at a Reynolds number of 6 million ([docs/wind_tunnel_check.md](docs/wind_tunnel_check.md)): on 11 NACA 4-digit sections the stall angle came out about 5.5° late and max lift about 0.35 high; on 5 NACA 230xx sections the stall angle was within about 1° and max lift within 0.03 on average. Faded, dashed parts of the charts are where NeuralFoil is unsure. The 0° to 90° drag curve blends NeuralFoil with flat-plate physics and is a rough estimate past stall.

The Flow view's panel method is checked by `tools/check_flow.py`: against exact Karman-Trefftz solutions its lift is within 0.11% and its surface Cp within 0.004 for 90% of points; on 400 random airfoils its lift at 2° and 4° is a median 9% above thin-airfoil theory (thickness adds lift) and 9% above NeuralFoil at a Reynolds number of 3 million (the boundary layer takes some away). It runs on every stored airfoil.

## Licences

NeuralFoil and AeroSandbox are MIT licensed (see `NEURALFOIL_LICENSE.txt`). The UIUC airfoil database shows a copyright notice and no licence; check its terms before sharing or selling the app.
