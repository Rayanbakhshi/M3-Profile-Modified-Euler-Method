import unittest

from app import build_gui, calculate_profile, normal_depth


class GVFCoreTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dict(B=4.0, Q=8.0, n=0.015, So=0.001,
                           Xmax=1000.0, Xp=500.0, dX=10.0)

    def test_m3_reference_critical_stop_and_table(self):
        inputs = dict(B=5.0, Q=10.0, n=0.015, So=0.001, Ys=0.45,
                      Xmax=100.0, Xp=20.0, dX=5.0)
        result = calculate_profile(**inputs)
        self.assertAlmostEqual(result["Yc"], 0.741533, delta=0.0005)
        self.assertAlmostEqual(result["Yn"], 1.124017, delta=0.001)
        self.assertEqual(result["profile_type"], "M3")
        self.assertEqual(result["direction"], "downstream")
        expected = [
            (0, 0.450000, 0.004337, 0.471687, 0.004461, 0.471997),
            (5, 0.471997, 0.004463, 0.494313, 0.004624, 0.494716),
            (10, 0.494716, 0.004628, 0.517855, 0.004841, 0.518388),
            (15, 0.518388, 0.004847, 0.542622, 0.005138, 0.543349),
            (20, 0.543349, 0.005148, 0.569087, 0.005564, 0.570129),
            (25, 0.570129, 0.005584, 0.598049, 0.006232, 0.599668),
            (30, 0.599668, 0.006278, 0.631056, 0.007448, 0.633982),
            (35, 0.633982, 0.007594, 0.671950, 0.010618, 0.679511),
        ]
        self.assertEqual(len(result["table"]), 9)
        for row, expected_row in zip(result["table"][:-1], expected):
            x, y, f, y_star, f_star, y_next = expected_row
            self.assertAlmostEqual(row["x"], x, delta=1e-9)
            self.assertAlmostEqual(row["y"], y, delta=0.001)
            self.assertAlmostEqual(row["k1"], f, delta=0.0003)
            self.assertAlmostEqual(row["y_star"], y_star, delta=0.001)
            self.assertAlmostEqual(row["k2"], f_star, delta=0.0003)
            self.assertAlmostEqual(row["y_corrected"], y_next, delta=0.001)
        self.assertAlmostEqual(result["table"][-1]["x"], 40.0)
        self.assertAlmostEqual(result["table"][-1]["y"], 0.6795, delta=0.001)
        self.assertIsNone(result["table"][-1]["k1"])
        self.assertTrue(result["critical_reached"])
        self.assertEqual(result["xj"], 40.0)
        self.assertAlmostEqual(result["y2j"], 0.807, delta=0.005)
        self.assertAlmostEqual(result["Yp"], 0.5433, delta=0.001)
        self.assertAlmostEqual(result["Fp"], 1.594, delta=0.01)
        self.assertNotAlmostEqual(result["Yp"], result["Yn"], delta=0.001)

    def test_m3_old_example_stops_near_critical(self):
        result = calculate_profile(Ys=0.3, **self.inputs)
        self.assertTrue(result["critical_reached"])
        self.assertEqual(result["x"][-1], 70.0)
        self.assertGreater(result["y"][-1], 0.65)
        self.assertLess(result["y"][-1], 0.70)
        self.assertTrue(all(
            result["y"][i] < result["y"][i + 1]
            for i in range(len(result["y"]) - 1)
        ))

    def test_m3_xp_after_computed_curve_is_not_available(self):
        inputs = dict(B=5.0, Q=10.0, n=0.015, So=0.001, Ys=0.45,
                      Xmax=100.0, Xp=80.0, dX=5.0)
        result = calculate_profile(**inputs)
        self.assertIsNone(result["Yp"])
        self.assertIsNone(result["Ap"])
        self.assertIsNone(result["Fp"])
        self.assertIn(
            "Xp is after the computed M3 curve (jump zone); depth not computed.",
            result["message"],
        )

    def test_m3_xp_is_clipped_and_xmax_can_precede_critical_depth(self):
        result = calculate_profile(
            B=5.0, Q=10.0, n=0.015, So=0.001, Ys=0.45,
            Xmax=10.0, Xp=-5.0, dX=5.0,
        )
        self.assertEqual(result["Xp"], 0.0)
        self.assertAlmostEqual(result["Yp"], 0.45)
        self.assertFalse(result["critical_reached"])
        self.assertIsNone(result["xj"])
        self.assertEqual(result["x"][-1], 10.0)
        self.assertEqual(
            result["message"],
            "M3 reaches Xmax before critical depth. Jump is not within "
            "0 <= x <= Xmax",
        )

    def test_m3_tailwater_mode(self):
        inputs = dict(B=5.0, Q=10.0, n=0.015, So=0.001, Ys=0.45,
                      Xmax=100.0, Xp=80.0, dX=5.0)
        result = calculate_profile(**inputs, jump_mode="tailwater")
        self.assertGreater(result["xj"], 0.0)
        self.assertLess(result["xj"], 5.0)
        self.assertAlmostEqual(result["xj"], 2.0, delta=0.2)
        self.assertAlmostEqual(result["Yp"], result["Yn"], delta=1e-9)

    def test_m1_example(self):
        result = calculate_profile(Ys=1.6, **self.inputs)
        self.assertEqual(result["profile_type"], "M1")
        self.assertEqual(result["direction"], "upstream")
        self.assertAlmostEqual(result["y"][0], 1.6)
        self.assertLess(result["y"][-1], result["y"][0])
        self.assertGreater(result["y"][-1], result["Yn"])

    def test_m2_example(self):
        result = calculate_profile(Ys=0.9, **self.inputs)
        self.assertEqual(result["profile_type"], "M2")
        self.assertEqual(result["direction"], "upstream")
        self.assertAlmostEqual(result["y"][0], 0.9)
        self.assertLess(result["y"][-1], result["Yn"])
        self.assertGreater(result["y"][-1], result["Yc"])

    def test_uniform_flow_message(self):
        Yn = normal_depth(8.0, 4.0, 0.015, 0.001)
        result = calculate_profile(Ys=Yn, **self.inputs)
        self.assertEqual(result["message"], "No GVF profile. Ys = Yn (uniform flow).")

    def test_steep_channel_message(self):
        result = calculate_profile(Ys=0.3, B=4.0, Q=8.0, n=0.015,
                                   So=0.02, Xmax=1000.0, Xp=500.0, dX=10.0)
        self.assertEqual(result["message"],
                         "Only mild slopes (Yn > Yc) are supported.")

    def test_gui_calculate_smoke_for_default_m1_m2_and_tailwater(self):
        gui = build_gui(run_mainloop=False)
        scenarios = (
            ({"Q": 10, "B": 5, "Ys": 0.45}, False, "M3", 9),
            ({"Q": 8, "B": 4, "Ys": 1.6}, False, "M1", None),
            ({"Q": 8, "B": 4, "Ys": 0.9}, False, "M2", None),
            ({"Q": 10, "B": 5, "Ys": 0.45}, True, "M3", None),
        )
        try:
            for values, tailwater, expected_profile, expected_rows in scenarios:
                for name, value in values.items():
                    entry = gui["entries"][name]
                    entry.delete(0, "end")
                    entry.insert(0, str(value))
                gui["tailwater_var"].set(tailwater)
                gui["calculate"]()
                gui["root"].update_idletasks()

                result = gui["result_state"]["result"]
                self.assertIsNotNone(result)
                self.assertEqual(result["profile_type"], expected_profile)
                self.assertEqual(
                    gui["status_var"].get(),
                    result["message"] or "Calculation completed.",
                )
                row_count = len(gui["table"].get_children())
                if expected_rows is not None:
                    self.assertEqual(row_count, expected_rows)
                else:
                    self.assertGreater(row_count, 0)
                if tailwater:
                    self.assertEqual(result["jump_mode"], "tailwater")
        finally:
            gui["root"].destroy()


if __name__ == "__main__":
    unittest.main()
