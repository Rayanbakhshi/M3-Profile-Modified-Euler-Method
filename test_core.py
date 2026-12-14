import unittest
from pathlib import Path

from app import build_gui, calculate_profile, normal_depth


REFERENCE = {
    "B": 5.0, "Q": 10.0, "n": 0.015, "So": 0.001, "Ys": 0.45,
    "Xmax": 100.0, "Xp": 20.0, "dX": 5.0,
}


class GVFCoreTests(unittest.TestCase):
    def test_m3_reference(self):
        result = calculate_profile(**REFERENCE)
        self.assertAlmostEqual(result["Yc"], 0.741533, delta=0.0005)
        self.assertAlmostEqual(result["Yn"], 1.124017, delta=0.001)
        expected = (
            (0, 0.450000, 0.004337, 0.471687, 0.004461, 0.471997),
            (5, 0.471997, 0.004463, 0.494313, 0.004624, 0.494716),
            (10, 0.494716, 0.004628, 0.517855, 0.004841, 0.518388),
            (15, 0.518388, 0.004847, 0.542622, 0.005138, 0.543349),
            (20, 0.543349, 0.005148, 0.569087, 0.005564, 0.570129),
            (25, 0.570129, 0.005584, 0.598049, 0.006232, 0.599668),
            (30, 0.599668, 0.006278, 0.631056, 0.007448, 0.633982),
            (35, 0.633982, 0.007594, 0.671950, 0.010618, 0.679511),
        )
        self.assertEqual(len(result["table"]), 9)
        for row, expected_row in zip(result["table"][:-1], expected):
            x, y, f, y_star, f_star, y_next = expected_row
            self.assertAlmostEqual(row["x"], x, delta=1e-9)
            for key, reference in (
                ("y", y), ("y_star", y_star), ("y_corrected", y_next)
            ):
                self.assertAlmostEqual(row[key], reference, delta=0.001)
            for key, reference in (("k1", f), ("k2", f_star)):
                self.assertAlmostEqual(row[key], reference, delta=0.0003)
        self.assertAlmostEqual(result["table"][-1]["x"], 40.0)
        self.assertAlmostEqual(result["table"][-1]["y"], 0.6795, delta=0.001)
        self.assertTrue(result["critical_reached"])
        self.assertAlmostEqual(result["gap"], 0.0620, delta=0.001)
        self.assertAlmostEqual(result["Yp"], 0.543349, delta=0.001)
        self.assertAlmostEqual(result["Fp"], 1.594, delta=0.01)

    def test_xp_zero_default_properties(self):
        result = calculate_profile(**dict(REFERENCE, Xp=0.0))
        self.assertAlmostEqual(result["Yp"], 0.45, delta=1e-6)
        self.assertAlmostEqual(result["Epi"], 0.1, delta=1e-6)
        self.assertAlmostEqual(result["Epy"], 0.55, delta=1e-6)
        self.assertAlmostEqual(result["Ap"], 2.25, delta=1e-6)
        self.assertAlmostEqual(result["Vp"], 4.444444, delta=1e-6)
        self.assertAlmostEqual(result["Fp"], 2.115323, delta=0.01)

    def test_xp_after_curve(self):
        result = calculate_profile(**dict(REFERENCE, Xp=80.0))
        self.assertIsNone(result["Yp"])
        self.assertIsNone(result["Ap"])
        self.assertIsNone(result["Fp"])
        self.assertEqual(
            result["message"],
            "Xp is after the computed M3 curve (jump zone); depth not computed.",
        )

    def test_long_m3_stops_before_critical(self):
        result = calculate_profile(
            B=4, Q=8, n=0.015, So=0.001, Ys=0.3,
            Xmax=1000, dX=10, Xp=0,
        )
        self.assertTrue(result["critical_reached"])
        self.assertGreaterEqual(result["x_end"], 60)
        self.assertLessEqual(result["x_end"], 80)
        self.assertTrue(all(a < b for a, b in zip(result["y"], result["y"][1:])))
        self.assertLess(result["y_end"], result["Yc"])

    def test_xmax_before_critical(self):
        result = calculate_profile(**dict(REFERENCE, Xmax=20.0))
        self.assertFalse(result["critical_reached"])
        self.assertEqual(result["x"][-1], 20.0)
        self.assertIn("Yc not reached", result["message"])

    def test_only_m3_and_mild_slopes(self):
        base = dict(B=4, Q=8, n=0.015, So=0.001, Xmax=100, dX=5, Xp=0)
        for depth in (0.9, 1.6, normal_depth(8, 4, 0.015, 0.001)):
            result = calculate_profile(Ys=depth, **base)
            self.assertTrue(result["message"].startswith(
                "Only the M3 profile is supported"
            ))
            self.assertIn("Yn", result)
            self.assertIn("Yc", result)
        steep = calculate_profile(
            B=4, Q=8, n=0.015, So=0.02, Ys=0.3,
            Xmax=100, dX=5, Xp=0,
        )
        self.assertEqual(
            steep["message"], "Only mild slopes (Yn > Yc) are supported."
        )

    def test_gui_smoke_and_save_figures(self):
        gui = build_gui(run_mainloop=False)
        try:
            self.assertEqual(gui["entries"]["Xp"].get(), "0")
            gui["calculate"]()
            gui["root"].update_idletasks()
            result = gui["result_state"]["result"]
            self.assertIsNotNone(result)
            self.assertEqual(len(result["table"]), 9)
            self.assertEqual(len(gui["table"].get_children()), 9)

            check = Path("check")
            check.mkdir(exist_ok=True)
            gui["longitudinal_figure"].savefig(check / "longitudinal.png")
            gui["section_figure"].savefig(check / "section.png")

            gui["entries"]["Ys"].delete(0, "end")
            gui["entries"]["Ys"].insert(0, "0.9")
            gui["calculate"]()
            self.assertTrue(gui["status_var"].get().startswith(
                "Only the M3 profile is supported"
            ))

            gui["entries"]["Ys"].delete(0, "end")
            gui["entries"]["Ys"].insert(0, "0.45")
            gui["entries"]["Xp"].delete(0, "end")
            gui["entries"]["Xp"].insert(0, "80")
            gui["calculate"]()
            self.assertTrue(all(
                entry.get() == "N/A"
                for entry in gui["property_entries"].values()
            ))
            gui["reset"]()
            self.assertEqual(gui["entries"]["Xp"].get(), "0")
        finally:
            gui["root"].destroy()


if __name__ == "__main__":
    unittest.main()
