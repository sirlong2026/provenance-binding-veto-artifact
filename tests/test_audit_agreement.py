import unittest

from scripts.audit_agreement import agreement, cohens_kappa, parse_rating


def table(both_yes, both_no, a_only, b_only):
    """Ratings for a 2x2 table with these four cells."""
    return (
        [(True, True)] * both_yes + [(False, False)] * both_no
        + [(True, False)] * a_only + [(False, True)] * b_only
    )


class CohensKappaTests(unittest.TestCase):
    def cells(self, pairs):
        return cohens_kappa([a for a, _ in pairs], [b for _, b in pairs])

    def test_textbook_table(self):
        # 15 yes-yes, 3 no-no, and one disagreement each way.
        result = self.cells(table(15, 3, 1, 1))
        self.assertEqual((result["n"], result["both_yes"], result["both_no"]), (20, 15, 3))
        self.assertAlmostEqual(result["observed_agreement"], 0.9)
        self.assertAlmostEqual(result["expected_agreement"], 0.68)
        self.assertAlmostEqual(result["kappa"], 0.6875)
        low, high = result["kappa_ci95"]
        self.assertLess(low, 0.6875)
        self.assertGreater(high, 0.6875)

    def test_kappa_is_undefined_when_a_rater_never_varies(self):
        result = self.cells(table(20, 0, 0, 0))
        self.assertEqual(result["observed_agreement"], 1.0)
        self.assertIsNone(result["kappa"])
        self.assertIsNone(result["kappa_ci95"])

    def test_independent_ratings_give_zero_kappa(self):
        # Equal cells in all four positions: the raters agree exactly at chance.
        result = self.cells(table(25, 25, 25, 25))
        self.assertAlmostEqual(result["observed_agreement"], 0.5)
        self.assertAlmostEqual(result["expected_agreement"], 0.5)
        self.assertAlmostEqual(result["kappa"], 0.0)

    def test_ratings_must_pair_up(self):
        with self.assertRaises(ValueError):
            cohens_kappa([True], [True, False])
        with self.assertRaises(ValueError):
            cohens_kappa([], [])

    def test_rating_parsing(self):
        self.assertIs(parse_rating(" Yes "), True)
        self.assertIs(parse_rating("FALSE"), False)
        self.assertIsNone(parse_rating(None))
        with self.assertRaises(ValueError):
            parse_rating("maybe")


class AgreementTests(unittest.TestCase):
    def test_unrated_rows_are_excluded_pairwise_and_counted(self):
        rows = [{"id": i, "author": "yes", "colleague": "yes" if i < 20 else ""}
                for i in range(40)]
        result = agreement(rows, "author", "colleague")
        self.assertEqual(result["rows"], 40)
        self.assertEqual(result["rows_excluded"], 20)
        self.assertEqual(result["a_unrated"], 0)
        self.assertEqual(result["b_unrated"], 20)
        self.assertEqual(result["agreement"]["n"], 20)
        self.assertEqual(result["model_calls"], 0)


if __name__ == "__main__":
    unittest.main()
