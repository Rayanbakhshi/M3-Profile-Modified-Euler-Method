# GVF M3 Profile

A Windows desktop application for Gradually Varied Flow in a prismatic rectangular
channel with a mild slope. It calculates the M3 profile using the modified Euler
(Heun) method. All hydraulic lengths use metres and discharge uses cubic metres per
second.

## Run from source

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

## Run tests

```powershell
python -m unittest -v test_core.py
```

## Rebuild the executable

```powershell
pyinstaller --onefile --windowed --name GVF_Mild_Profiles app.py
```

The executable is created at `dist/GVF_Mild_Profiles.exe`.

## Method

The M3 calculation starts at `x = 0`, `y = Ys` and marches downstream in fixed
`dX` steps (shortening the last step at `Xmax`). For each step, the water-surface
slope is `dy/dx = (So - Se) / (1 - Fr^2)`. The predictor is
`y* = y + k1 * dx`, and the corrected depth is
`y_next = y + 0.5 * (k1 + k2) * dx`.

If a candidate step has `y* >= Yc`, `y_next >= Yc`, or `Fr2(y*) >= 1`, that
step is rejected. The profile ends at the last accepted node before critical
depth, where the Heun slope becomes singular. The plot indicates a schematic
hydraulic jump after that node; jump depths are not calculated. If `Xmax` is
reached first, the profile ends there without a jump. Only mild slopes
(`Yn > Yc`) and M3 starting depths (`Ys < Yc`) are supported; tailwater mode
and M1/M2 profiles are not included.
