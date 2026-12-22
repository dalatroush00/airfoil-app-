# Stall angle and max lift: NeuralFoil against wind tunnel tests

Smooth NACA sections at a Reynolds number of 6 million. Tunnel values: Abbott & von Doenhoff, *Theory of Wing Sections* (1949), read from D. Ciliberti's digitised family curves (GPL-3.0, not shipped with the app). App values: NeuralFoil 'large', Ncrit 9, on the app's fixed-point shapes, with the app's own stall rule.

| Family | Airfoil | Thickness | Tunnel stall | App stall | Tunnel max lift | App max lift |
|---|---|---|---|---|---|---|
| NACA 4-digit, symmetric | NACA 0006 | 6% | 10.0° | 14.5° | 0.87 | 1.43 |
| NACA 4-digit, symmetric | NACA 0008 | 8% | 11.2° | 17.5° | 1.17 | 1.66 |
| NACA 4-digit, symmetric | NACA 0009 | 9% | 12.0° | 18.0° | 1.33 | 1.71 |
| NACA 4-digit, symmetric | NACA 0010 | 10% | 12.9° | 19.0° | 1.44 | 1.75 |
| NACA 4-digit, symmetric | NACA 0012 | 12% | 15.0° | 19.5° | 1.57 | 1.79 |
| NACA 4-digit, cambered (24xx) | NACA 2408 | 8% | 12.0° | 18.0° | 1.47 | 1.83 |
| NACA 4-digit, cambered (24xx) | NACA 2410 | 10% | 12.0° | 19.0° | 1.59 | 1.88 |
| NACA 4-digit, cambered (24xx) | NACA 2412 | 12% | 15.0° | 19.5° | 1.69 | 1.88 |
| NACA 4-digit, cambered (24xx) | NACA 2415 | 15% | 16.0° | 20.0° | 1.61 | 1.88 |
| NACA 4-digit, cambered (24xx) | NACA 2418 | 18% | 14.0° | 20.0° | 1.48 | 1.84 |
| NACA 4-digit, cambered (24xx) | NACA 2421 | 21% | 15.0° | 20.5° | 1.39 | 1.79 |
| NACA 5-digit (230xx) | NACA 23012 | 12% | 18.0° | 16.5° | 1.76 | 1.64 |
| NACA 5-digit (230xx) | NACA 23015 | 15% | 18.0° | 19.5° | 1.71 | 1.83 |
| NACA 5-digit (230xx) | NACA 23018 | 18% | 16.0° | 17.0° | 1.59 | 1.56 |
| NACA 5-digit (230xx) | NACA 23021 | 21% | 15.0° | 16.5° | 1.50 | 1.62 |
| NACA 5-digit (230xx) | NACA 23024 | 24% | 15.0° | 16.0° | 1.30 | 1.07 |

Over 16 airfoils the app's stall angle is +4.0° off on average (4.2° typical size), and max lift +0.23 (0.28 typical size).

- NACA 4-digit, symmetric: stall +5.5°, max lift +0.40 over 5 airfoils
- NACA 4-digit, cambered (24xx): stall +5.5°, max lift +0.31 over 6 airfoils
- NACA 5-digit (230xx): stall +0.7°, max lift -0.03 over 5 airfoils

The tunnel values are family curves read off printed charts, so each one carries its own reading error of a few tenths of a degree.
