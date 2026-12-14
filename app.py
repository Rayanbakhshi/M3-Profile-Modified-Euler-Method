"""M3 gradually varied flow calculations for a rectangular channel."""

import csv
import math
import tkinter as tk
from tkinter import filedialog, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


G = 9.81
TABLE_HEADERS = ("i", "x_i (m)", "y_i (m)", "f_i = (dy/dx)_i",
                 "y* (predictor)", "f* = (dy/dx)*", "y_(i+1) corrected")


def rectangular_geometry(B, y):
    area = B * y
    perimeter = B + 2.0 * y
    return area, perimeter, area / perimeter, B


def normal_depth(Q, B, n, So, tolerance=1e-10, max_iterations=200):
    if any(value <= 0 for value in (Q, B, n, So)):
        raise ValueError("Q, B, n, and So must be greater than zero.")
    low, high = 0.0, 1.0
    while B * high / n * (B * high / (B + 2.0 * high)) ** (2 / 3) * math.sqrt(So) < Q:
        high *= 2.0
    for _ in range(max_iterations):
        middle = 0.5 * (low + high)
        area, _, radius, _ = rectangular_geometry(B, middle)
        calculated_Q = area * radius ** (2.0 / 3.0) * math.sqrt(So) / n
        if abs(calculated_Q - Q) <= tolerance:
            return middle
        if calculated_Q < Q:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def critical_depth(Q, B):
    return ((Q / B) ** 2 / G) ** (1.0 / 3.0)


def friction_slope(Q, B, n, y):
    area, _, radius, _ = rectangular_geometry(B, y)
    return n * n * Q * Q / (area * area * radius ** (4.0 / 3.0))


def froude_number_squared(Q, B, y):
    area, _, _, top_width = rectangular_geometry(B, y)
    return Q * Q * top_width / (G * area ** 3)


def water_surface_slope(Q, B, n, So, y):
    if y <= 0:
        raise ValueError("Depth must be positive.")
    Se = friction_slope(Q, B, n, y)
    Fr2 = froude_number_squared(Q, B, y)
    if abs(1.0 - Fr2) < 1e-12:
        return math.copysign(float("inf"), So - Se)
    return (So - Se) / (1.0 - Fr2)


def validate_inputs(values):
    labels = (("Q", "Discharge Q"), ("B", "Width B"), ("n", "Manning n"),
              ("So", "Channel slope So"), ("Ys", "Known depth Ys"),
              ("Xmax", "Maximum distance Xmax"), ("dX", "Step dX"))
    for name, label in labels:
        if not math.isfinite(values[name]) or values[name] <= 0:
            return label + " must be greater than zero."
    if not math.isfinite(values["Xp"]):
        return "Property distance Xp must be finite."
    return None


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


def interpolate_depth(x_values, y_values, x_target):
    if len(x_values) == 1 or x_target <= x_values[0]:
        return y_values[0]
    if x_target >= x_values[-1]:
        return y_values[-1]
    for i, (x1, x2) in enumerate(zip(x_values, x_values[1:])):
        if x1 <= x_target <= x2:
            fraction = (x_target - x1) / (x2 - x1)
            return y_values[i] + fraction * (y_values[i + 1] - y_values[i])
    raise ValueError("Property distance is outside the profile.")


def calculate_profile(Q, B, n, So, Ys, Xmax, Xp, dX):
    error = validate_inputs(dict(Q=Q, B=B, n=n, So=So, Ys=Ys, Xmax=Xmax,
                                 Xp=Xp, dX=dX))
    if error:
        return {"message": error}

    Yn = normal_depth(Q, B, n, So)
    Yc = critical_depth(Q, B)
    if Yn <= Yc:
        return {"Yn": Yn, "Yc": Yc,
                "message": "Only mild slopes (Yn > Yc) are supported."}
    if Ys >= Yc:
        return {"Yn": Yn, "Yc": Yc, "message":
                "Only the M3 profile is supported: Ys must be less than "
                "Yc = {:.4f} m.".format(Yc)}

    x_values, y_values = [0.0], [Ys]
    table_rows = []
    x, y = 0.0, Ys
    critical_reached = False

    while x < Xmax:
        dx = min(dX, Xmax - x)
        k1, y_star, k2, y_corrected = modified_euler_step(Q, B, n, So, x, y, dx)
        if y_star >= Yc or y_corrected >= Yc:
            critical_reached = True
            break
        table_rows.append(dict(i=len(table_rows), x=x, y=y, k1=k1,
                               y_star=y_star, k2=k2,
                               y_corrected=y_corrected))
        x += dx
        if abs(x - Xmax) < 1e-12:
            x = Xmax
        y = y_corrected
        x_values.append(x)
        y_values.append(y)

    x_end, y_end = x_values[-1], y_values[-1]
    gap = Yc - y_end if critical_reached else None
    table_rows.append(dict(i=len(table_rows), x=x_end, y=y_end, k1=None,
                           y_star=None, k2=None, y_corrected=None))

    Xp = min(max(Xp, 0.0), Xmax)
    if Xp <= x_end:
        Yp = interpolate_depth(x_values, y_values, Xp)
        Ap = B * Yp
        Vp = Q / Ap
        Tp = B
        Fp = Vp / math.sqrt(G * Yp)
        Epi = So * (Xmax - Xp)
        Epy = Epi + Yp
    else:
        Yp = Ap = Vp = Tp = Fp = Epi = Epy = None

    if critical_reached:
        message = (
            "M3 computed from x = 0 to x = {:.3f} m "
            "(y = {:.4f} m, {:.4f} m below Yc = {:.4f} m). "
            "The hydraulic jump follows; its depths (up to Yn = {:.4f} m) "
            "cannot be computed."
        ).format(x_end, y_end, gap, Yc, Yn)
    else:
        message = "Yc not reached within Xmax. M3 computed from x = 0 to Xmax."
    if Xp > x_end:
        message = "Xp is after the computed M3 curve (jump zone); depth not computed."

    return {
        "Yn": Yn, "Yc": Yc, "profile_type": "M3", "x": x_values,
        "y": y_values, "x_end": x_end, "y_end": y_end, "gap": gap,
        "critical_reached": critical_reached, "table": table_rows,
        "message": message, "Xp": Xp, "Yp": Yp, "Ap": Ap, "Vp": Vp,
        "Tp": Tp, "Fp": Fp, "Epi": Epi, "Epy": Epy,
    }


def build_gui(run_mainloop=True):
    root = tk.Tk()
    root.title("GVF Mild-Channel Profiles")
    root.geometry("1400x850")
    if not run_mainloop:
        root.withdraw()
    ttk.Style(root).configure("TLabel", padding=2)
    outer = ttk.Frame(root, padding=10)
    outer.pack(fill="both", expand=True)
    outer.columnconfigure(1, weight=1)
    outer.rowconfigure(0, weight=1)
    left = ttk.LabelFrame(outer, text="INPUTS", padding=10)
    right = ttk.LabelFrame(outer, text="OUTPUTS", padding=10)
    left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
    right.grid(row=0, column=1, sticky="nsew")
    labels = (
        ("Q", "Q [m3/s]", "10"), ("B", "B [m]", "5"),
        ("n", "Manning n", "0.015"), ("So", "Channel slope So [m/m]", "0.001"),
        ("Ys", "Known depth Ys [m]", "0.45"),
        ("Xmax", "Maximum distance Xmax [m]", "100"),
        ("Xp", "Property distance Xp [m]", "0"), ("dX", "Step dX [m]", "5"),
    )
    entries = {}
    for row, (key, label, default) in enumerate(labels):
        ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(left, width=18)
        entry.insert(0, default)
        entry.grid(row=row, column=1, sticky="ew", pady=3)
        entries[key] = entry
    status_var = tk.StringVar(value="Enter values, then select Calculate.")
    status_label = ttk.Label(left, textvariable=status_var, wraplength=250,
                             foreground="blue")
    status_label.grid(row=len(labels), column=0, columnspan=2, sticky="ew",
                      pady=(8, 5))
    output_panel = ttk.Frame(right)
    output_panel.pack(fill="x", pady=(0, 6))
    general = ttk.LabelFrame(output_panel, text="GENERAL OUTPUTS", padding=8)
    properties = ttk.LabelFrame(output_panel, text="PROPERTIES AT Xp", padding=8)
    general.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
    properties.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
    general_fields = (("Yn", "Normal depth Yn [m]"),
                      ("Yc", "Critical depth Yc [m]"), ("profile", "GVF profile"))
    property_fields = (
        ("Yp", "Water depth Yp [m]"), ("Epy", "Water surface elevation Epy [m]"),
        ("Epi", "Invert elevation Epi [m]"), ("Fp", "Froude number Fp"),
        ("Vp", "Velocity Vp [m/s]"), ("Tp", "Top width Tp [m]"),
        ("Ap", "Channel area Ap [m2]"),
    )
    def make_outputs(parent, fields):
        outputs = {}
        for row, (key, label) in enumerate(fields):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
            output = ttk.Entry(parent, width=16, state="readonly")
            output.grid(row=row, column=1, sticky="ew", pady=2)
            outputs[key] = output
        return outputs
    general_entries = make_outputs(general, general_fields)
    property_entries = make_outputs(properties, property_fields)
    notebook = ttk.Notebook(right)
    notebook.pack(fill="both", expand=True)
    longitudinal_tab, section_tab, table_tab = [ttk.Frame(notebook) for _ in range(3)]
    notebook.add(longitudinal_tab, text="Longitudinal Profile")
    notebook.add(section_tab, text="Cross Section at Xp")
    notebook.add(table_tab, text="Table")
    longitudinal_figure = Figure(figsize=(7, 4), dpi=100)
    longitudinal_canvas = FigureCanvasTkAgg(longitudinal_figure, master=longitudinal_tab)
    longitudinal_canvas.get_tk_widget().pack(fill="both", expand=True)
    section_figure = Figure(figsize=(7, 4), dpi=100)
    section_canvas = FigureCanvasTkAgg(section_figure, master=section_tab)
    section_canvas.get_tk_widget().pack(fill="both", expand=True)
    table_frame = ttk.Frame(table_tab)
    table_frame.pack(fill="both", expand=True)
    columns = ("i", "x", "y", "k1", "y_star", "k2", "y_corrected")
    tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=20)
    headings = (
        ("i", "i"), ("x", "x_i (m)"), ("y", "y_i (m)"),
        ("k1", "f_i = (dy/dx)_i"), ("y_star", "y* (predictor)"),
        ("k2", "f* = (dy/dx)*"), ("y_corrected", "y_(i+1) corrected"),
    )
    for column, heading in headings:
        tree.heading(column, text=heading)
        tree.column(column, width=110, minwidth=95, anchor="e")
    tree.column("i", width=45, minwidth=45, stretch=False, anchor="center")
    tree.pack(side="top", fill="both", expand=True)
    vertical_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
    horizontal_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vertical_scroll.set, xscrollcommand=horizontal_scroll.set)
    vertical_scroll.pack(side="right", fill="y")
    horizontal_scroll.pack(side="bottom", fill="x")
    result_state = {"result": None, "inputs": None}

    def set_readonly(entry, text):
        entry.config(state="normal")
        entry.delete(0, tk.END)
        entry.insert(0, text)
        entry.config(state="readonly")

    def clear_outputs():
        for entry in list(general_entries.values()) + list(property_entries.values()):
            set_readonly(entry, "Not computed")

    def clear_results():
        result_state["result"] = result_state["inputs"] = None
        for item in tree.get_children():
            tree.delete(item)
        longitudinal_figure.clear()
        longitudinal_canvas.draw()
        section_figure.clear()
        section_canvas.draw()

    def table_values(row):
        return (
            row["i"], "{:.3f}".format(row["x"]), "{:.6f}".format(row["y"]),
            "" if row["k1"] is None else "{:.6f}".format(row["k1"]),
            "" if row["y_star"] is None else "{:.6f}".format(row["y_star"]),
            "" if row["k2"] is None else "{:.6f}".format(row["k2"]),
            "" if row["y_corrected"] is None
            else "{:.6f}".format(row["y_corrected"]),
        )

    def draw_profile(result, inputs):
        longitudinal_figure.clear()
        section_figure.clear()
        Yn, Yc = result["Yn"], result["Yc"]
        Ys, Xmax, Xp = inputs["Ys"], inputs["Xmax"], result["Xp"]
        B, So = inputs["B"], inputs["So"]
        x_values, y_values = result["x"], result["y"]
        depth_scale = max(Yn, Ys)
        axis = longitudinal_figure.add_subplot(111)
        axis.plot([0, Xmax], [So * Xmax, 0], color="black", linewidth=3, label="Channel bed")
        for depth, color, style, label in (
            (Yn, "green", "--", "Normal depth"),
            (Yc, "red", ":", "Critical depth"),
        ):
            axis.plot([0, Xmax], [So * Xmax + depth, depth], color=color,
                      linestyle=style, linewidth=1.5, label=label)
        bed_values = [So * (Xmax - x) for x in x_values]
        water_values = [bed + depth for bed, depth in zip(bed_values, y_values)]
        axis.plot(x_values, water_values, color="blue", linewidth=2, label="Water surface", zorder=5)
        x_end, y_end = result["x_end"], result["y_end"]
        if result["critical_reached"]:
            width = max(0.04 * Xmax, 2.0 * inputs["dX"])
            start_elevation = So * (Xmax - x_end) + y_end
            end_elevation = So * (Xmax - (x_end + width)) + Yn
            rise = end_elevation - start_elevation
            jump_x = [x_end + i * width / 6 for i in range(7)]
            jump_y = [
                start_elevation + i * rise / 6
                + (0 if i in (0, 6) else (0.08 * rise if i % 2 else -0.08 * rise))
                for i in range(7)
            ]
            axis.plot(jump_x, jump_y, color="blue", linewidth=2.5, zorder=6)
            axis.plot(
                [x_end + width, x_end + width + 0.06 * Xmax],
                [end_elevation] * 2, color="gray", linestyle="--", linewidth=1.2)
            axis.text(x_end + width + 0.012 * Xmax,
                0.5 * (start_elevation + end_elevation), "Hydraulic jump - not computed",
                ha="left", va="center",
                fontsize=8, color="darkblue",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )
            axis.text(
                0.98, 0.96,
                "M3 computed to x = {:.2f} m, y = {:.4f} m\n"
                "(Yc - y = {:.4f} m)".format(x_end, y_end, result["gap"]),
                transform=axis.transAxes, ha="right", va="top", fontsize=8,
                color="0.35", bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.85})
        dimension_x = 0.03 * Xmax
        dimension_bed = So * (Xmax - dimension_x)
        axis.annotate(
            "", xy=(dimension_x, dimension_bed + Ys), xytext=(dimension_x, dimension_bed),
            arrowprops={"arrowstyle": "<->", "color": "blue"})
        axis.text(dimension_x + 0.008 * Xmax, dimension_bed + 0.5 * Ys,
            "Ys = {:.3f} m".format(Ys), color="blue", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        xp_depth, marker_color = (result["Yp"], "purple") if Xp <= x_end else (Yc, "gray")
        xp_bed = So * (Xmax - Xp)
        xp_top = xp_bed + xp_depth
        axis.plot([Xp, Xp], [xp_bed, xp_top], color=marker_color, linestyle="-.", linewidth=1.0, zorder=4)
        axis.text(Xp + 0.004 * Xmax, xp_top + 0.015 * depth_scale, "Xp",
                  color=marker_color, fontsize=7, ha="left", va="bottom")
        label_candidates = [fraction * x_end for fraction in (0.60, 0.75, 0.45, 0.90)]
        label_x = next(
            (x for x in label_candidates if x >= 0.08 * Xmax and abs(x - Xp) >= 0.08 * Xmax),
            max(label_candidates, key=lambda x: min(abs(x), abs(x - Xp))),
        )
        label_y = interpolate_depth(x_values, y_values, label_x)
        axis.text(
            label_x, So * (Xmax - label_x) + label_y + 0.06 * depth_scale,
            "M3", fontweight="bold", fontsize=13,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        axis.annotate(
            "Q", xy=(0.14, 0.96), xycoords="axes fraction", xytext=(0.02, 0.96),
            textcoords="axes fraction", arrowprops={"arrowstyle": "->", "color": "black", "lw": 2},
            fontsize=11, ha="center", va="center")
        axis.set_ylim(-0.1 * Yn, So * Xmax + 1.35 * Yn)
        axis.set_xlim(0, Xmax)
        axis.set_xlabel("Distance X [m]")
        axis.set_ylabel("Elevation [m]")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8)
        axis.grid(True, alpha=0.25)
        longitudinal_figure.text(0.5, 0.99,
            "M3 | Yn={:.4f} m  Yc={:.4f} m  Ys={:.4f} m".format(Yn, Yc, Ys),
            ha="center", va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.9})
        longitudinal_figure.tight_layout(rect=[0, 0.14, 1, 0.94])
        longitudinal_canvas.draw()
        section_axis = section_figure.add_subplot(111)
        Yp = result["Yp"]
        wall_top = 1.3 * max(Yc, Yp if Yp is not None else 0.0, Ys)
        section_axis.plot([0, 0, None, B, B, None, 0, B],
                          [0, wall_top, None, 0, wall_top, None, 0, 0],
                          color="black", linewidth=3)
        if Yp is not None:
            section_axis.fill([0, B, B, 0], [0, 0, Yp, Yp], color="lightblue")
            section_axis.plot([0, B], [Yp, Yp], color="blue", linewidth=2)
            section_axis.annotate("", xy=(-0.15 * B, Yp), xytext=(-0.15 * B, 0),
                                  arrowprops={"arrowstyle": "<->"})
            section_axis.text(-0.25 * B, Yp / 2, "Yp = {:.3f} m".format(Yp),
                              va="center", ha="center", rotation=90)
            section_axis.text(1.1 * B, wall_top * 0.8,
                "Ap = {:.4f} m2\nVp = {:.4f} m/s\nFp = {:.4f}".format(
                    result["Ap"], result["Vp"], result["Fp"]),
                ha="left", va="top", fontsize=9)
        else:
            section_axis.text(B / 2, wall_top * 0.5, "Xp is outside the computed curve",
                              ha="center", va="center", color="red")
        section_axis.annotate("", xy=(B, -0.18 * wall_top), xytext=(0, -0.18 * wall_top),
                              arrowprops={"arrowstyle": "<->"})
        section_axis.text(B / 2, -0.27 * wall_top, "B = {:.3f} m".format(B),
                          ha="center", va="top")
        section_axis.set_xlim(-0.4 * B, 1.7 * B)
        section_axis.set_ylim(-0.38 * wall_top, 1.4 * wall_top)
        section_axis.set_aspect("equal", adjustable="box")
        section_axis.set_xlabel("Width [m]")
        section_axis.set_ylabel("Depth [m]")
        section_axis.set_title("Rectangular Cross Section at Xp")
        section_axis.grid(True, alpha=0.25)
        section_figure.tight_layout()
        section_canvas.draw()
        for row in result["table"]:
            tree.insert("", "end", values=table_values(row))

    def read_inputs():
        try:
            return {key: float(entry.get()) for key, entry in entries.items()}
        except ValueError as error:
            raise ValueError("All input fields must contain numeric values.") from error

    def calculate():
        try:
            inputs = read_inputs()
        except ValueError as error:
            clear_outputs()
            clear_results()
            status_var.set(str(error))
            status_label.config(foreground="red")
            return

        result = calculate_profile(**inputs)
        status_var.set(result["message"])
        if "Yn" in result:
            set_readonly(general_entries["Yn"], "{:.6f}".format(result["Yn"]))
            set_readonly(general_entries["Yc"], "{:.6f}".format(result["Yc"]))
        else:
            set_readonly(general_entries["Yn"], "Not computed")
            set_readonly(general_entries["Yc"], "Not computed")
        if "profile_type" not in result:
            set_readonly(general_entries["profile"], "Not computed")
            for entry in property_entries.values():
                set_readonly(entry, "N/A")
            clear_results()
            status_label.config(foreground="red")
            return

        set_readonly(general_entries["profile"], "M3")
        for key in ("Yp", "Epy", "Epi", "Fp", "Vp", "Tp", "Ap"):
            value = result[key]
            set_readonly(
                property_entries[key],
                "N/A" if value is None else "{:.6f}".format(value),
            )
        clear_results()
        result_state["result"], result_state["inputs"] = result, inputs
        draw_profile(result, inputs)
        status_label.config(
            foreground="red" if result["Yp"] is None else "green"
        )

    def reset():
        defaults = {
            "Q": "10", "B": "5", "n": "0.015", "So": "0.001",
            "Ys": "0.45", "Xmax": "100", "Xp": "0", "dX": "5",
        }
        for key, value in defaults.items():
            entries[key].delete(0, tk.END)
            entries[key].insert(0, value)
        clear_outputs()
        clear_results()
        status_var.set("Defaults restored.")
        status_label.config(foreground="blue")

    def export_csv():
        result = result_state["result"]
        if result is None:
            status_var.set("Calculate a profile before exporting.")
            status_label.config(foreground="red")
            return
        path = filedialog.asksaveasfilename(
            title="Export GVF table", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if path:
            with open(path, "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(TABLE_HEADERS)
                writer.writerows(table_values(row) for row in result["table"])
            status_var.set("CSV exported successfully.")
            status_label.config(foreground="green")

    ttk.Button(left, text="Click to Calculate", command=calculate).grid(
        row=len(labels) + 1, column=0, columnspan=2, sticky="ew", pady=(8, 3)
    )
    ttk.Button(left, text="Reset to defaults", command=reset).grid(
        row=len(labels) + 2, column=0, columnspan=2, sticky="ew", pady=3
    )
    ttk.Button(table_tab, text="Export CSV", command=export_csv).pack(
        side="top", anchor="e", padx=5, pady=5
    )
    clear_outputs()
    if run_mainloop:
        root.mainloop()
        return None
    return {
        "root": root, "calculate": calculate, "reset": reset,
        "entries": entries, "table": tree, "status_var": status_var,
        "result_state": result_state,
        "longitudinal_figure": longitudinal_figure,
        "section_figure": section_figure,
        "general_entries": general_entries,
        "property_entries": property_entries,
    }


if __name__ == "__main__":
    build_gui()
