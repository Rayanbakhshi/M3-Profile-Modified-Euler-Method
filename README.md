# GVF Mild-Channel Profiles

A Windows desktop application for Gradually Varied Flow in a prismatic rectangular
channel with a mild slope. It calculates M1, M2, and M3 profiles using the modified
Euler (Heun) method. All hydraulic lengths use metres and discharge uses cubic metres
per second.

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

For each step, the water-surface slope is
`dy/dx = (So - Se) / (1 - Fr^2)`. The predictor is
`y* = y + dy/dx * dx`, and the corrected depth is
`y_next = y + 0.5 * (k1 + k2) * dx`.

For M3 profiles, the default calculation marches downstream and stops before a
Heun step reaches 0.97 of critical depth. The hydraulic jump is shown at the
last computed node; the downstream M2 depths are not computed. The optional
"Locate jump with sequent depth (tailwater = Yn)" setting restores the
tailwater-based jump location and normal-depth continuation.
