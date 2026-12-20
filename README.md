# Airfoil Finder

Type an airfoil's name and see it right away, on your phone or computer. Python only, built with [Flet](https://flet.dev).

## What it does

- **Search** 3,882 airfoils: 2,174 from the UIUC Airfoil Coordinates Database (as bundled with AeroSandbox) and 1,708 NACA 4- and 5-digit airfoils generated from the NACA equations (`tools/generate_naca.py`), or list them all sorted by max lift, lift-to-drag, drag or stall angle.
- **Fixed points:** every airfoil is also stored at the same 201 points (101 cosine-spaced stations per surface, chord 0 to 1) plus 18 Kulfan (CST) shape numbers.
- **Angle of attack:** a slider tilts the airfoil from -10° to +25° about the quarter chord.
- **Lift and drag:** NeuralFoil curves at 7 Reynolds numbers (50,000 to 10,000,000), with stall angle, max lift, best lift-to-drag, minimum drag, zero-lift angle, lift slope and a rough 0° to 90° drag curve.
- **Build:** turn the airfoil on screen into a wing, a blade or a whole rotor, or an airfoil-shaped diffuser ring. Set lengths, chords, sweep, dihedral, twist (or the Betz-optimum chord and twist for a wind turbine), a different tip airfoil, and the material, solid or hollow. See mass, lift, rpm, power and a rough root stress check, then save or share it as an STL mesh, SolidWorks XYZ curves or a station table.
- **Morphing:** blend two airfoils (by their shape numbers or point by point), see the 10 most similar airfoils, drag points by hand, find the blend that hits a target max lift, and save or copy the result as a `.dat` file. Lift and drag for new shapes are worked out on the phone.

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
| `nf_large.json` | NeuralFoil's "large" network weights, used on the phone for morphed shapes |

Rebuild `aero.bin` and `aero_index.json` with `python tools/build_aero_data.py` (needs `numpy aerosandbox neuralfoil`).

## Accuracy

Lift and drag come from [NeuralFoil](https://pypi.org/project/NeuralFoil/), a neural network trained on XFOIL, for smooth air (Ncrit 9). Like XFOIL, it tends to put max lift and the stall angle a little high compared with wind tunnel tests. Faded, dashed parts of the charts are where NeuralFoil is unsure. The 0° to 90° drag curve blends NeuralFoil with flat-plate physics and is a rough estimate past stall.

## Licences

NeuralFoil and AeroSandbox are MIT licensed (see `NEURALFOIL_LICENSE.txt`). The UIUC airfoil database shows a copyright notice and no licence; check its terms before sharing or selling the app.
