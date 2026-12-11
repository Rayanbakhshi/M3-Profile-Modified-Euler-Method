"""Calculation core for Gradually Varied Flow in a rectangular channel."""

import math
import tkinter as tk
from tkinter import ttk, filedialog
import csv

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


G = 9.81
Y_STOP_FACTOR = 0.97
TABLE_HEADERS = (
    "i",
    "x_i (m)",
    "y_i (m)",
    "f_i = (dy/dx)_i",
    "y* (predictor)",
    "f* = (dy/dx)*",
    "y_(i+1) corrected",
)


# Rectangular area, perimeter, hydraulic radius, and top width.
def rectangular_geometry(B, y):
    A = B * y
    P = B + 2.0 * y
    R = A / P
    T = B
    return A, P, R, T


# Uniform-flow depth: solve Manning's equation with bisection.
def normal_depth(Q, B, n, So, tolerance=1e-10, max_iterations=200):
    if any(value <= 0 for value in (Q, B, n, So)):
        raise ValueError("Q, B, n, and So must be greater than zero.")

    low = 0.0
    high = 1.0
    while (1.0 / n) * (B * high) * (
        (B * high) / (B + 2.0 * high)
    ) ** (2.0 / 3.0) * math.sqrt(So) < Q:
        high *= 2.0

    for _ in range(max_iterations):
        middle = 0.5 * (low + high)
        A, _, R, _ = rectangular_geometry(B, middle)
        calculated_Q = (1.0 / n) * A * R ** (2.0 / 3.0) * math.sqrt(So)
        if abs(calculated_Q - Q) <= tolerance:
            return middle
        if calculated_Q < Q:
            low = middle
        else:
            high = middle

    return 0.5 * (low + high)


# Critical depth for a rectangular channel.
def critical_depth(Q, B):
    q = Q / B
    return (q * q / G) ** (1.0 / 3.0)


# Friction slope using Manning's equation.
def friction_slope(Q, B, n, y):
    A, _, R, _ = rectangular_geometry(B, y)
    return n * n * Q * Q / (A * A * R ** (4.0 / 3.0))


# Square of the Froude number.
def froude_number_squared(Q, B, y):
    A, _, _, T = rectangular_geometry(B, y)
    return Q * Q * T / (G * A ** 3)


# Water-surface slope dy/dx.
def water_surface_slope(Q, B, n, So, y):
    if y <= 0:
        raise ValueError("Depth must be positive.")
    Se = friction_slope(Q, B, n, y)
    Fr2 = froude_number_squared(Q, B, y)
    denominator = 1.0 - Fr2
    if abs(denominator) < 1e-12:
        return math.copysign(float("inf"), So - Se)
    return (So - Se) / denominator


# Validate all inputs and return a clear input-validation message.
def validate_inputs(values):
    names = ("Q", "B", "n", "So", "Ys", "Xmax", "dX")
    labels = {
        "Q": "Discharge Q",
        "B": "Width B",
        "n": "Manning n",
        "So": "Channel slope So",
        "Ys": "Known depth Ys",
        "Xmax": "Maximum distance Xmax",
        "dX": "Step dX",
    }
    for name in names:
        if not math.isfinite(values[name]) or values[name] <= 0:
            return labels[name] + " must be greater than zero."
    if not math.isfinite(values["Xp"]):
        return "Property distance Xp must be finite."
    return None


# Return the Heun (improved Euler) values for one step.
def modified_euler_step(Q, B, n, So, x, y, dx):
    k1 = water_surface_slope(Q, B, n, So, y)
    y_star = y + k1 * dx
    if y_star <= 0:
        raise ValueError("The predictor produced a negative or zero depth.")
    k2 = water_surface_slope(Q, B, n, So, y_star)
    y_corrected = y + 0.5 * (k1 + k2) * dx
    if y_corrected <= 0:
        raise ValueError("The corrected depth became negative or zero.")
    return k1, y_star, k2, y_corrected


# Interpolate depth from a profile array.
def interpolate_depth(x_values, y_values, x_target):
    if len(x_values) < 2:
        return y_values[0]
    if x_target <= min(x_values):
        minimum_index = x_values.index(min(x_values))
        return y_values[minimum_index]
    if x_target >= max(x_values):
        maximum_index = x_values.index(max(x_values))
        return y_values[maximum_index]

    for i in range(len(x_values) - 1):
        x1, x2 = x_values[i], x_values[i + 1]
        y1, y2 = y_values[i], y_values[i + 1]
        if min(x1, x2) <= x_target <= max(x1, x2):
            if x2 == x1:
                return y1
            fraction = (x_target - x1) / (x2 - x1)
            return y1 + fraction * (y2 - y1)
    return y_values[-1]


# Find a sequent depth and the hydraulic-jump location on an M3 curve.
def hydraulic_jump_location(Q, B, x_values, y_values, Yn):
    if not y_values:
        return None
    for i in range(1, len(y_values)):
        y1_prev = y_values[i - 1]
        y1 = y_values[i]
        Fr_prev_sq = froude_number_squared(Q, B, y1_prev)
        Fr_sq = froude_number_squared(Q, B, y1)
        y2_prev = 0.5 * y1_prev * (
            math.sqrt(1.0 + 8.0 * Fr_prev_sq) - 1.0
        )
        y2 = 0.5 * y1 * (
            math.sqrt(1.0 + 8.0 * Fr_sq) - 1.0
        )
        if y2_prev > Yn and y2 <= Yn:
            if y2_prev != y2:
                fraction = (y2_prev - Yn) / (y2_prev - y2)
                fraction = min(1.0, max(0.0, fraction))
                xj = x_values[i - 1] + fraction * (
                    x_values[i] - x_values[i - 1]
                )
            else:
                xj = x_values[i]
            y1j = interpolate_depth(x_values, y_values, xj)
            return xj, y1j, Yn
    return None


# Calculate the GVF profile and all core result fields.
def calculate_profile(Q, B, n, So, Ys, Xmax, Xp, dX,
                      jump_mode="critical"):
    values = {"Q": Q, "B": B, "n": n, "So": So, "Ys": Ys,
              "Xmax": Xmax, "Xp": Xp, "dX": dX}
    validation_message = validate_inputs(values)
    if validation_message:
        return {"message": validation_message}
    if jump_mode not in ("critical", "tailwater"):
        raise ValueError("jump_mode must be 'critical' or 'tailwater'.")

    Yn = normal_depth(Q, B, n, So)
    Yc = critical_depth(Q, B)
    if Yn <= Yc:
        return {
            "Yn": Yn,
            "Yc": Yc,
            "message": "Only mild slopes (Yn > Yc) are supported.",
        }
    if Ys == Yn:
        return {"Yn": Yn, "Yc": Yc,
                "message": "No GVF profile. Ys = Yn (uniform flow)."}
    if Ys == Yc:
        return {"Yn": Yn, "Yc": Yc,
                "message": "Ys = Yc: critical depth, dy/dx is singular."}
    if Ys > Yn:
        profile_type = "M1"
        direction = "upstream"
    elif Ys > Yc:
        profile_type = "M2"
        direction = "upstream"
    else:
        profile_type = "M3"
        direction = "downstream"

    x_values = []
    y_values = []
    k1_values = []
    y_star_values = []
    k2_values = []
    y_corrected_values = []
    messages = []

    if profile_type in ("M1", "M2"):
        x = Xmax
        y = Ys
        step_sign = -1.0
        end = 0.0
    else:
        x = 0.0
        y = Ys
        step_sign = 1.0
        end = Xmax

    x_values.append(x)
    y_values.append(y)
    table_rows = []
    reached_critical = False
    approaching = False

    xj = None
    y1j = None
    y2j = None
    if profile_type == "M3" and jump_mode == "tailwater":
        Fr_initial_sq = froude_number_squared(Q, B, y)
        y2_initial = 0.5 * y * (
            math.sqrt(1.0 + 8.0 * Fr_initial_sq) - 1.0
        )
        if y2_initial <= Yn:
            xj = 0.0
            y1j = y
            y2j = Yn
            messages.append("Hydraulic jump at x = 0.000 m.")

    while xj is None and (
        (step_sign > 0 and x < Xmax - 1e-10) or (
        step_sign < 0 and x > 1e-10
        )
    ):
        remaining = abs(end - x)
        dx = step_sign * min(dX, remaining)
        next_x = x + dx
        if abs(next_x - end) < 1e-12:
            next_x = end

        Fr2 = froude_number_squared(Q, B, y)
        if profile_type != "M3" and Fr2 > 0.95:
            reached_critical = True
            approaching = True
            messages.append("approaching critical depth - rapidly varied flow")
            break

        k1, y_star, k2, y_corrected = modified_euler_step(
            Q, B, n, So, x, y, dx
        )
        if profile_type == "M3" and jump_mode == "critical" and (
            y_star >= Y_STOP_FACTOR * Yc
            or y_corrected >= Y_STOP_FACTOR * Yc
        ):
            reached_critical = True
            approaching = True
            xj = x
            y1j = y
            Fr2_at_end = froude_number_squared(Q, B, y1j)
            y2j = 0.5 * y1j * (
                math.sqrt(1.0 + 8.0 * Fr2_at_end) - 1.0
            )
            messages.append(
                "M3 computed up to x = {:.3f} m (y = {:.4f} m, near Yc). "
                "Hydraulic jump follows; depths after the jump (M2 zone) "
                "are not computed.".format(x, y)
            )
            break

        table_rows.append({
            "i": len(table_rows),
            "x": x,
            "y": y,
            "k1": k1,
            "y_star": y_star,
            "k2": k2,
            "y_corrected": y_corrected,
        })
        x_values.append(next_x)
        y_values.append(y_corrected)
        k1_values.append(k1)
        y_star_values.append(y_star)
        k2_values.append(k2)
        y_corrected_values.append(y_corrected)
        x = next_x
        y = y_corrected
        if profile_type == "M3" and jump_mode == "tailwater":
            Fr_y_sq = froude_number_squared(Q, B, y)
            y2 = 0.5 * y * (
                math.sqrt(1.0 + 8.0 * Fr_y_sq) - 1.0
            )
            if y2 <= Yn:
                jump = hydraulic_jump_location(
                    Q, B, x_values, y_values, Yn
                )
                if jump is not None:
                    xj, y1j, y2j = jump
                    messages.append(
                        "Hydraulic jump at x = {:.3f} m.".format(xj)
                    )
                    break

    if profile_type == "M3" and jump_mode == "critical" and xj is None:
        messages.append(
            "M3 reaches Xmax before critical depth. Jump is not within "
            "0 <= x <= Xmax"
        )
    elif profile_type == "M3" and jump_mode == "tailwater" and xj is None:
        messages.append("Jump is not within 0 <= x <= Xmax")

    table_rows.append({
        "i": len(table_rows),
        "x": x_values[-1],
        "y": y_values[-1],
        "k1": None,
        "y_star": None,
        "k2": None,
        "y_corrected": None,
    })

    Xp_effective = min(max(Xp, 0.0), Xmax)
    if (profile_type == "M3" and jump_mode == "tailwater"
            and xj is not None and Xp_effective >= xj):
        Yp = Yn
        message_extra = None
    elif (profile_type == "M3" and jump_mode == "critical"
          and reached_critical and Xp_effective > x_values[-1]):
        Yp = None
        message_extra = (
            "Xp is after the computed M3 curve (jump zone); depth not computed."
        )
    elif Xp_effective < min(x_values) or Xp_effective > max(x_values):
        Yp = None
        message_extra = "N/A"
    else:
        Yp = interpolate_depth(x_values, y_values, Xp_effective)
        message_extra = None

    if Yp is None:
        Epi = None
        Epy = None
        Ap = None
        Vp = None
        Tp = None
        Fp = None
    else:
        Epi = So * (Xmax - Xp_effective)
        Epy = Epi + Yp
        Ap = B * Yp
        Vp = Q / Ap
        Tp = B
        Fp = Vp / math.sqrt(G * Yp)

    if message_extra:
        messages.append(message_extra)

    return {
        "Yn": Yn,
        "Yc": Yc,
        "profile_type": profile_type,
        "direction": direction,
        "x": x_values,
        "y": y_values,
        "k1": [None] + k1_values,
        "y_star": [None] + y_star_values,
        "k2": [None] + k2_values,
        "y_corrected": [None] + y_corrected_values,
        "table": table_rows,
        "messages": messages,
        "message": " ".join(messages),
        "xj": xj,
        "y1j": y1j,
        "y2j": y2j,
        "Xp": Xp_effective,
        "Yp": Yp,
        "Epi": Epi,
        "Epy": Epy,
        "Ap": Ap,
        "Vp": Vp,
        "Tp": Tp,
        "Fp": Fp,
        "approaching_critical": approaching,
        "reached_critical": reached_critical,
        "critical_reached": reached_critical,
        "jump_mode": jump_mode,
    }


# Build the Tkinter window and input/output controls.
def build_gui(run_mainloop=True):
    root = tk.Tk()
    root.title("GVF Mild-Channel Profiles")
    root.geometry("1400x850")
    if not run_mainloop:
        root.withdraw()

    style = ttk.Style(root)
    style.configure("TLabel", padding=2)
    style.configure("TButton", padding=5)

    outer = ttk.Frame(root, padding=10)
    outer.pack(fill="both", expand=True)
    outer.columnconfigure(0, weight=0)
    outer.columnconfigure(1, weight=1)
    outer.rowconfigure(0, weight=1)

    left = ttk.LabelFrame(outer, text="INPUTS", padding=10)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

    right = ttk.LabelFrame(outer, text="OUTPUTS", padding=10)
    right.grid(row=0, column=1, sticky="nsew")

    labels = [
        ("Q", "Q [m3/s]", "10"),
        ("B", "B [m]", "5"),
        ("n", "Manning n", "0.015"),
        ("So", "Channel slope So [m/m]", "0.001"),
        ("Ys", "Known depth Ys [m]", "0.45"),
        ("Xmax", "Maximum dist Xmax [m]", "100"),
        ("Xp", "Property dist Xp [m]", "20"),
        ("dX", "Step dX [m]", "5"),
    ]
    entries = {}

    for row, (key, label_text, default) in enumerate(labels):
        ttk.Label(left, text=label_text).grid(
            row=row, column=0, sticky="w", pady=3
        )
        entry = ttk.Entry(left, width=18)
        entry.insert(0, default)
        entry.grid(row=row, column=1, sticky="ew", pady=3)
        entries[key] = entry

    tailwater_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        left,
        text="Tailwater jump (y2 = Yn)",
        variable=tailwater_var,
    ).grid(row=len(labels), column=0, columnspan=2, sticky="w", pady=4)

    status_var = tk.StringVar(
        value="Enter values, then select Click to Calculate."
    )
    status_label = ttk.Label(
        left,
        textvariable=status_var,
        wraplength=250,
        foreground="blue",
    )
    status_label.grid(row=len(labels) + 1, column=0, columnspan=2,
                      sticky="ew", pady=(8, 5))

    output_panel = ttk.Frame(right)
    output_panel.pack(fill="x", pady=(0, 6))
    output_panel.columnconfigure(0, weight=1)
    output_panel.columnconfigure(1, weight=1)

    general = ttk.LabelFrame(
        output_panel, text="GENERAL OUTPUTS", padding=8
    )
    general.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

    properties = ttk.LabelFrame(
        output_panel, text="PROPERTIES AT Xp", padding=8
    )
    properties.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

    general_fields = [
        ("Yn", "Normal depth Yn [m]"),
        ("Yc", "Critical depth Yc [m]"),
        ("profile", "GVF profile"),
    ]
    general_entries = {}
    for row, (key, label_text) in enumerate(general_fields):
        ttk.Label(general, text=label_text).grid(
            row=row, column=0, sticky="w", pady=2
        )
        output = ttk.Entry(general, width=16, state="readonly")
        output.grid(row=row, column=1, sticky="ew", pady=2)
        general_entries[key] = output

    property_fields = [
        ("Yp", "Water depth Yp [m]"),
        ("Epy", "Water surf elev Epy [m]"),
        ("Epi", "Invert elev Epi [m]"),
        ("Fp", "Froude number Fp"),
        ("Vp", "Velocity Vp [m/s]"),
        ("Tp", "Top width Tp [m]"),
        ("Ap", "Channel area Ap [m2]"),
    ]
    property_entries = {}
    for row, (key, label_text) in enumerate(property_fields):
        ttk.Label(properties, text=label_text).grid(
            row=row, column=0, sticky="w", pady=2
        )
        output = ttk.Entry(properties, width=16, state="readonly")
        output.grid(row=row, column=1, sticky="ew", pady=2)
        property_entries[key] = output

    notebook = ttk.Notebook(right)
    notebook.pack(fill="both", expand=True)

    longitudinal_tab = ttk.Frame(notebook)
    section_tab = ttk.Frame(notebook)
    table_tab = ttk.Frame(notebook)
    notebook.add(longitudinal_tab, text="Longitudinal Profile")
    notebook.add(section_tab, text="Cross Section at Xp")
    notebook.add(table_tab, text="Table")

    longitudinal_figure = Figure(figsize=(7, 4), dpi=100)
    longitudinal_canvas = FigureCanvasTkAgg(
        longitudinal_figure, master=longitudinal_tab
    )
    longitudinal_canvas.get_tk_widget().pack(fill="both", expand=True)

    section_figure = Figure(figsize=(7, 4), dpi=100)
    section_canvas = FigureCanvasTkAgg(section_figure, master=section_tab)
    section_canvas.get_tk_widget().pack(fill="both", expand=True)

    table_frame = ttk.Frame(table_tab)
    table_frame.pack(fill="both", expand=True)
    table_columns = (
        "i", "x", "y", "k1", "y_star", "k2", "y_corrected"
    )
    table = ttk.Treeview(
        table_frame, columns=table_columns, show="headings", height=20
    )
    table_headings = (
        ("i", "i"),
        ("x", "x_i (m)"),
        ("y", "y_i (m)"),
        ("k1", "f_i = (dy/dx)_i"),
        ("y_star", "y* (predictor)"),
        ("k2", "f* = (dy/dx)*"),
        ("y_corrected", "y_(i+1) corrected"),
    )
    for column, heading in table_headings:
        table.heading(column, text=heading)
        table.column(column, width=110, minwidth=95, stretch=True, anchor="e")
    table.column("i", width=45, minwidth=45, stretch=False, anchor="center")
    table.pack(side="top", fill="both", expand=True)

    table_scroll = ttk.Scrollbar(
        table_frame, orient="vertical", command=table.yview
    )
    table.configure(yscrollcommand=table_scroll.set)
    table_scroll.pack(side="right", fill="y")
    horizontal_scroll = ttk.Scrollbar(
        table_frame, orient="horizontal", command=table.xview
    )
    table.configure(xscrollcommand=horizontal_scroll.set)
    horizontal_scroll.pack(side="bottom", fill="x")

    result_state = {"result": None, "inputs": None}

    def format_table_row(row):
        return (
            row["i"],
            "{:.3f}".format(row["x"]),
            "{:.6f}".format(row["y"]),
            "" if row["k1"] is None else "{:.6f}".format(row["k1"]),
            "" if row["y_star"] is None
            else "{:.6f}".format(row["y_star"]),
            "" if row["k2"] is None else "{:.6f}".format(row["k2"]),
            "" if row["y_corrected"] is None
            else "{:.6f}".format(row["y_corrected"]),
        )

    # Refresh the longitudinal profile, cross section, and table.
    def refresh_plots_and_table(result, inputs):
        longitudinal_figure.clear()
        section_figure.clear()

        profile_type = result["profile_type"]
        Yn = result["Yn"]
        Yc = result["Yc"]
        Ys = inputs["Ys"]
        Xmax = inputs["Xmax"]
        Xp = result["Xp"]
        B = inputs["B"]
        So = inputs["So"]
        x_values = list(result["x"])
        y_values = list(result["y"])
        bed = [So * (Xmax - x) for x in x_values]
        water = [b + y for b, y in zip(bed, y_values)]
        xj = result["xj"]
        y1j = result["y1j"]
        y2j = result["y2j"]
        max_depth = max(Yn, Ys)

        axis = longitudinal_figure.add_subplot(111)
        axis.plot([0, Xmax], [So * Xmax, 0],
                  color="black", linewidth=3, label="Channel bed")
        axis.plot([0, Xmax],
                  [So * Xmax + Yn, Yn],
                  color="green", linestyle="--", linewidth=1.5,
                  label="Normal depth line")
        axis.plot([0, Xmax],
                  [So * Xmax + Yc, Yc],
                  color="red", linestyle=":", linewidth=1.5,
                  label="Critical depth line")

        if profile_type == "M3" and result["jump_mode"] == "tailwater":
            curve_x = [x for x in x_values if x <= xj] if xj is not None else x_values
            if xj is not None and (not curve_x or curve_x[-1] != xj):
                curve_x.append(xj)
            curve_y = [
                interpolate_depth(x_values, y_values, x) for x in curve_x
            ]
            curve_bed = [So * (Xmax - x) for x in curve_x]
            axis.plot(
                curve_x, [b + y for b, y in zip(curve_bed, curve_y)],
                color="blue", linewidth=2, label="Water surface", zorder=5
            )
            if xj is not None:
                axis.plot(
                    [xj, Xmax],
                    [So * (Xmax - xj) + Yn, Yn],
                    color="blue", linewidth=2, zorder=5
                )
        else:
            axis.plot(x_values, water, color="blue", linewidth=2,
                      label="Water surface", zorder=5)

        if profile_type in ("M1", "M2"):
            control_x = Xmax
        else:
            control_x = 0.0
        control_bed = So * (Xmax - control_x)
        inside_x = control_x
        if control_x == 0:
            inside_x = min(0.04 * Xmax, Xmax)
        elif control_x == Xmax:
            inside_x = max(Xmax - 0.04 * Xmax, 0)
        axis.annotate(
            "", xy=(inside_x, control_bed + Ys),
            xytext=(inside_x, control_bed),
            arrowprops={"arrowstyle": "<->", "color": "blue"}
        )
        axis.text(
            inside_x + 0.008 * Xmax,
            control_bed + 0.5 * Ys,
            "Ys = {:.3f} m".format(Ys),
            color="blue", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8}
        )

        if result["Yp"] is not None:
            Yp = result["Yp"]
            Epi = result["Epi"]
            Epy = result["Epy"]
            xp_bed = So * (Xmax - Xp)
            axis.plot(
                [Xp, Xp], [xp_bed, xp_bed + Yp],
                color="purple", linestyle="-.", linewidth=1.2
            )
            label_x = min(Xp + 0.025 * Xmax, 0.96 * Xmax)
            axis.text(
                label_x,
                xp_bed + Yp + 0.04 * max(Yn, Ys),
                "Yp={:.3f} m\nEpi={:.3f} m\nEpy={:.3f} m".format(
                    Yp, Epi, Epy
                ),
                color="purple", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85}
            )

        if result["Yp"] is not None:
            Yp = result["Yp"]
            xp_bed = So * (Xmax - Xp)
            axis.plot(
                [Xp, Xp], [xp_bed, xp_bed + Yp],
                color="purple", linestyle="-.", linewidth=1.0, zorder=4
            )
            label_x = min(Xp + 0.015 * Xmax, 0.92 * Xmax)
            axis.text(
                label_x, xp_bed + Yp + 0.025 * max_depth,
                "Yp={:.3f} m\nEpi={:.3f} m\nEpy={:.3f} m".format(
                    Yp, result["Epi"], result["Epy"]
                ),
                color="purple", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85}
            )
        else:
            axis.axvline(Xp, color="gray", linewidth=0.8, zorder=3)
            axis.text(
                min(Xp + 0.012 * Xmax, 0.9 * Xmax),
                0.08 * max_depth, "Xp: not computed",
                color="gray", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85}
            )

        if (profile_type == "M3" and xj is not None
                and result["jump_mode"] == "critical"):
            bed_j = So * (Xmax - xj)
            w = max(0.03 * Xmax, 2.0 * inputs["dX"])
            jump_x = [xj + i * w / 5.0 for i in range(6)]
            jump_y = []
            for i in range(6):
                fraction = i / 5.0
                end_elevation = So * (Xmax - (xj + w)) + y2j
                straight = bed_j + y1j + fraction * (
                    end_elevation - (bed_j + y1j)
                )
                if i not in (0, 5):
                    offset = (0.06 * (y2j - y1j)
                              if i % 2 else -0.06 * (y2j - y1j))
                    straight += offset
                jump_y.append(straight)
            axis.plot(jump_x, jump_y, color="blue", linewidth=2.5, zorder=6)
            axis.text(
                xj + 0.25 * w,
                max(jump_y) + 0.05 * max_depth,
                "Hydraulic Jump",
                ha="center", va="bottom", fontsize=9, color="darkblue",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9}
            )
            tail_elevation = So * (Xmax - (xj + w)) + y2j
            tail_x = xj + w + 0.05 * Xmax
            axis.plot(
                [xj + w, tail_x], [tail_elevation, tail_elevation],
                color="gray", linestyle="--", linewidth=1.2, zorder=4
            )
            axis.text(
                xj + w + 0.01 * Xmax,
                tail_elevation + 0.025 * max_depth,
                "M2 after jump - not computed",
                fontsize=7, color="gray", ha="left", va="bottom"
            )

        computed_length = max(x_values) - min(x_values)
        if computed_length > 0:
            if profile_type == "M3":
                label_x = min(x_values) + 0.2 * computed_length
            else:
                label_x = max(x_values) - 0.2 * computed_length
        else:
            label_x = x_values[0]
        label_y = interpolate_depth(x_values, y_values, label_x)
        axis.text(
            label_x,
            So * (Xmax - label_x) + label_y + 0.06 * max_depth,
            profile_type, fontsize=13, fontweight="bold",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8}
        )

        axis.annotate(
            "Q",
            xy=(0.14, 0.96), xycoords="axes fraction",
            xytext=(0.02, 0.96),
            arrowprops={"arrowstyle": "->", "color": "black", "lw": 2},
            fontsize=11, ha="center", va="center"
        )
        axis.set_ylim(-0.1 * max_depth, So * Xmax + 1.35 * max_depth)
        axis.set_xlim(0, Xmax)
        axis.set_xlabel("Distance X [m]")
        axis.set_ylabel("Elevation [m]")
        axis.set_title("Longitudinal Profile (Elevation vs X)")
        axis.legend(loc="upper center",
                    bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8)
        axis.grid(True, alpha=0.25)
        longitudinal_figure.text(
            0.5, 0.985,
            "{}  |  Yn={:.4f} m  Yc={:.4f} m  Ys={:.4f} m".format(
                profile_type, Yn, Yc, Ys
            ),
            ha="center", va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9}
        )
        longitudinal_figure.tight_layout(rect=[0, 0.14, 1, 0.93])
        longitudinal_canvas.draw()

        section_axis = section_figure.add_subplot(111)
        Yp = result["Yp"]
        wall_top = 1.3 * max(Yc, Yp if Yp is not None else 0.0, Ys)
        section_axis.plot([0, 0], [0, wall_top], color="black", linewidth=3)
        section_axis.plot([B, B], [0, wall_top], color="black", linewidth=3)
        section_axis.plot([0, B], [0, 0], color="black", linewidth=3)
        if Yp is not None:
            section_axis.fill([0, B, B, 0], [0, 0, Yp, Yp],
                              color="lightblue")
            section_axis.plot([0, B], [Yp, Yp],
                              color="blue", linewidth=2)
            section_axis.annotate(
                "", xy=(-0.15 * B, Yp), xytext=(-0.15 * B, 0),
                arrowprops={"arrowstyle": "<->"}
            )
            section_axis.text(
                -0.25 * B, Yp / 2,
                "Yp = {:.3f} m".format(Yp),
                va="center", ha="center", rotation=90
            )
            section_axis.text(
                1.1 * B, wall_top * 0.8,
                "Ap = {:.4f} m2\nVp = {:.4f} m/s\nFp = {:.4f}".format(
                    result["Ap"], result["Vp"], result["Fp"]
                ),
                ha="left", va="top", fontsize=9
            )
        else:
            section_axis.text(
                B / 2, wall_top * 0.5,
                "Xp is outside the computed curve",
                ha="center", va="center", color="red"
            )
        section_axis.annotate(
            "", xy=(B, -0.18 * wall_top),
            xytext=(0, -0.18 * wall_top),
            arrowprops={"arrowstyle": "<->"}
        )
        section_axis.text(
            B / 2, -0.27 * wall_top,
            "B = {:.3f} m".format(B),
            ha="center", va="top"
        )
        section_axis.set_xlim(-0.4 * B, 1.7 * B)
        section_axis.set_ylim(-0.38 * wall_top, 1.4 * wall_top)
        section_axis.set_aspect("equal", adjustable="box")
        section_axis.set_xlabel("Width [m]")
        section_axis.set_ylabel("Depth [m]")
        section_axis.set_title("Rectangular Cross Section at Xp")
        section_axis.grid(True, alpha=0.25)
        section_figure.tight_layout()
        section_canvas.draw()

        for item in table.get_children():
            table.delete(item)
        for row in result["table"]:
            table.insert("", "end", values=format_table_row(row))

    def set_readonly(entry, text):
        entry.config(state="normal")
        entry.delete(0, tk.END)
        entry.insert(0, text)
        entry.config(state="readonly")

    def clear_outputs():
        for entry in general_entries.values():
            set_readonly(entry, "Not computed")
        for entry in property_entries.values():
            set_readonly(entry, "Not computed")

    # Export the displayed profile table to CSV.
    def export_csv():
        if result_state["result"] is None:
            status_var.set("Calculate a profile before exporting.")
            status_label.config(foreground="red")
            return
        path = filedialog.asksaveasfilename(
            title="Export GVF table",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not path:
            return
        result = result_state["result"]
        with open(path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(TABLE_HEADERS)
            for row in result["table"]:
                writer.writerow(format_table_row(row))
        status_var.set("CSV exported successfully.")
        status_label.config(foreground="green")

    def read_inputs():
        try:
            return {
                "Q": float(entries["Q"].get()),
                "B": float(entries["B"].get()),
                "n": float(entries["n"].get()),
                "So": float(entries["So"].get()),
                "Ys": float(entries["Ys"].get()),
                "Xmax": float(entries["Xmax"].get()),
                "Xp": float(entries["Xp"].get()),
                "dX": float(entries["dX"].get()),
            }
        except ValueError:
            raise ValueError("All input fields must contain numeric values.")

    def calculate():
        try:
            inputs = read_inputs()
            jump_mode = "tailwater" if tailwater_var.get() else "critical"
            result = calculate_profile(**inputs, jump_mode=jump_mode)
            message = result.get("message", "")

            if "Yn" not in result or "profile_type" not in result:
                clear_outputs()
                set_readonly(general_entries["Yn"], "Not computed")
                set_readonly(general_entries["Yc"], "Not computed")
                set_readonly(general_entries["profile"], "Not computed")
                result_state["result"] = None
                result_state["inputs"] = None
                status_var.set(message)
                status_label.config(foreground="red")
                return

            set_readonly(general_entries["Yn"], "{:.6f}".format(result["Yn"]))
            set_readonly(general_entries["Yc"], "{:.6f}".format(result["Yc"]))
            set_readonly(
                general_entries["profile"],
                result["profile_type"],
            )

            if result["Yp"] is None:
                for entry in property_entries.values():
                    set_readonly(entry, "N/A")
            else:
                set_readonly(property_entries["Yp"], "{:.6f}".format(result["Yp"]))
                set_readonly(property_entries["Epy"], "{:.6f}".format(result["Epy"]))
                set_readonly(property_entries["Epi"], "{:.6f}".format(result["Epi"]))
                set_readonly(property_entries["Fp"], "{:.6f}".format(result["Fp"]))
                set_readonly(property_entries["Vp"], "{:.6f}".format(result["Vp"]))
                set_readonly(property_entries["Tp"], "{:.6f}".format(result["Tp"]))
                set_readonly(property_entries["Ap"], "{:.6f}".format(result["Ap"]))

            result_state["result"] = result
            result_state["inputs"] = inputs
            refresh_plots_and_table(result, inputs)

            status_var.set(message or "Calculation completed.")
            status_label.config(
                foreground="red" if result.get("approaching_critical")
                or "jump" in message.lower()
                else "green"
            )
        except Exception as error:
            clear_outputs()
            status_var.set(str(error))
            status_label.config(foreground="red")

    def reset():
        defaults = {
            "Q": "10",
            "B": "5",
            "n": "0.015",
            "So": "0.001",
            "Ys": "0.45",
            "Xmax": "100",
            "Xp": "20",
            "dX": "5",
        }
        for key, value in defaults.items():
            entries[key].delete(0, tk.END)
            entries[key].insert(0, value)
        tailwater_var.set(False)
        clear_outputs()
        result_state["result"] = None
        result_state["inputs"] = None
        for item in table.get_children():
            table.delete(item)
        longitudinal_figure.clear()
        longitudinal_canvas.draw()
        section_figure.clear()
        section_canvas.draw()
        status_var.set("Defaults restored.")
        status_label.config(foreground="blue")

    ttk.Button(
        left, text="Click to Calculate", command=calculate
    ).grid(row=len(labels) + 2, column=0, columnspan=2,
           sticky="ew", pady=(8, 3))
    ttk.Button(
        left, text="Reset to defaults", command=reset
    ).grid(row=len(labels) + 3, column=0, columnspan=2,
           sticky="ew", pady=3)
    ttk.Button(
        table_tab, text="Export CSV", command=export_csv
    ).pack(side="top", anchor="e", padx=5, pady=5)
    clear_outputs()
    if run_mainloop:
        root.mainloop()
        return None
    return {
        "root": root,
        "calculate": calculate,
        "entries": entries,
        "table": table,
        "tailwater_var": tailwater_var,
        "status_var": status_var,
        "result_state": result_state,
    }


if __name__ == "__main__":
    build_gui()
