from __future__ import annotations

import math
import unittest

from healthcare_ai_eval.metrics import (
    cohens_kappa,
    cost_per_successful_task,
    mcnemar_test,
    pass_at_1,
    pass_power_k,
    spearman_rank_correlation,
    wilson_ci,
)
from healthcare_ai_eval.schemas import (
    GradingResult,
    TrajectoryRecord,
)


class TestMetrics(unittest.TestCase):
    def test_pass_rates(self) -> None:
        self.assertAlmostEqual(pass_at_1([True, False, True, True]), 0.75)
        self.assertAlmostEqual(pass_at_1([]), 0.0)
        self.assertAlmostEqual(
            pass_power_k(
                {
                    "t1": [True, True, True],
                    "t2": [True, False, True],
                    "t3": [False, False, False],
                }
            ),
            1.0 / 3.0,
        )
        with self.assertRaises(ValueError):
            pass_power_k({"t1": [True, True, True], "t2": [True]})

    def test_wilson_ci(self) -> None:
        low, high = wilson_ci(46, 100)
        self.assertGreater(low, 0.36)
        self.assertLess(low, 0.37)
        self.assertGreater(high, 0.55)
        self.assertLess(high, 0.57)

        self.assertEqual(wilson_ci(0, 100)[0], 0.0)
        self.assertEqual(wilson_ci(100, 100)[1], 1.0)

    def test_mcnemar_test(self) -> None:
        # Zero discordant pairs
        same = mcnemar_test([True, False, True], [True, False, True])
        self.assertEqual(same["b"], 0)
        self.assertEqual(same["c"], 0)
        self.assertAlmostEqual(same["exact_p_value"], 1.0)

        # Strongly asymmetric: b=10, c=0 -> exact p = 2 / 2^10 = 2 / 1024
        res = mcnemar_test([True] * 10 + [False] * 5, [False] * 15)
        self.assertEqual(res["b"], 10)
        self.assertEqual(res["c"], 0)
        self.assertAlmostEqual(res["exact_p_value"], 2.0 / 1024.0)

        # Large discordant count (>= 1024) must not overflow float conversion
        large_sym = mcnemar_test(
            [True] * 600 + [False] * 600,
            [False] * 600 + [True] * 600,
        )
        self.assertEqual(large_sym["b"], 600)
        self.assertEqual(large_sym["c"], 600)
        self.assertAlmostEqual(large_sym["exact_p_value"], 1.0, places=6)

        large_asym = mcnemar_test(
            [True] * 650 + [False] * 550,
            [False] * 650 + [True] * 550,
        )
        self.assertGreater(large_asym["exact_p_value"], 0.0)
        self.assertLess(large_asym["exact_p_value"], 0.01)

    def test_cohens_kappa(self) -> None:
        self.assertAlmostEqual(cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)
        self.assertAlmostEqual(cohens_kappa([1, 1], [1, 1]), 1.0)

    def test_spearman_rank_correlation(self) -> None:
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        # Tie handling and constant variance
        tied = spearman_rank_correlation([1.0, 2.0, 2.0, 4.0], [1.0, 3.0, 3.0, 5.0])
        self.assertTrue(math.isclose(tied, 1.0))
        self.assertEqual(spearman_rank_correlation([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]), 0.0)

    def test_cost_per_successful_task(self) -> None:
        trajs = [
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t1",
                model_id="m",
                estimated_cost_usd=1.0,
            ),
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t2",
                model_id="m",
                estimated_cost_usd=2.0,
            ),
        ]
        results_one_pass = [
            GradingResult(
                run_id="r1", benchmark="b", task_id="t1", model_id="m", passed=True, score=1.0
            ),
            GradingResult(
                run_id="r1", benchmark="b", task_id="t2", model_id="m", passed=False, score=0.0
            ),
        ]
        self.assertAlmostEqual(cost_per_successful_task(trajs, results_one_pass), 3.0)

        results_none = [
            GradingResult(
                run_id="r1", benchmark="b", task_id="t1", model_id="m", passed=False, score=0.0
            ),
            GradingResult(
                run_id="r1", benchmark="b", task_id="t2", model_id="m", passed=False, score=0.0
            ),
        ]
        self.assertIsNone(cost_per_successful_task(trajs, results_none))

        # Mismatched trace_id raises ValueError instead of silently skewing cost
        mismatched = [
            GradingResult(
                run_id="r1", benchmark="b", task_id="missing", model_id="m", passed=True, score=1.0
            )
        ]
        with self.assertRaises(ValueError):
            cost_per_successful_task(trajs, mismatched)

        # Duplicate GradingResult trace_ids are rejected
        with self.assertRaises(ValueError):
            cost_per_successful_task(trajs, [results_one_pass[0], results_one_pass[0]])

        # Retry spend on same trace_id + ungraded errored spend in same slice are included
        trajs_with_retries = [
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t1",
                model_id="m",
                estimated_cost_usd=0.5,
                error="429",
            ),
            *trajs,
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t3",
                model_id="m",
                estimated_cost_usd=1.5,
                error="500",
            ),
            # Errored trajectory from a different model must not contaminate this slice
            TrajectoryRecord(
                run_id="r1",
                benchmark="b",
                task_id="t9",
                model_id="other-model",
                estimated_cost_usd=99.0,
                error="500",
            ),
        ]
        self.assertAlmostEqual(
            cost_per_successful_task(trajs_with_retries, results_one_pass),
            5.0,
        )
