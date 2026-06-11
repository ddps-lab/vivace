from __future__ import annotations

import unittest

import polars as pl

from vivace_olap.ir import (
    BooleanExpr,
    ColumnPredicate,
    logical_plan_from_dict,
    logical_plan_to_dict,
    macro_plan_for_query,
    predicate_to_polars,
)
from vivace_olap.core.config import QUERY_SPECS

AWS_QUERY_SPEC = QUERY_SPECS["aws"]["default"]


class IrPolarsExprTests(unittest.TestCase):
    def test_column_and_boolean_predicates_compile_to_polars(self) -> None:
        frame = pl.DataFrame(
            {
                "SpotPrice": [0.03, 0.08, 0.02],
                "Savings": [90.0, 40.0, 10.0],
            }
        )
        predicate = BooleanExpr(
            op="and",
            operands=(
                ColumnPredicate(column="SpotPrice", op="lt", value=0.05),
                ColumnPredicate(column="Savings", op="ge", value=50.0),
            ),
        )

        actual = frame.filter(predicate_to_polars(predicate))

        self.assertEqual(actual["SpotPrice"].to_list(), [0.03])

    def test_not_predicate_compiles_to_polars(self) -> None:
        frame = pl.DataFrame({"SpotPrice": [0.03, 0.08]})
        predicate = BooleanExpr(
            op="not",
            operands=(ColumnPredicate(column="SpotPrice", op="lt", value=0.05),),
        )

        actual = frame.filter(predicate_to_polars(predicate))

        self.assertEqual(actual["SpotPrice"].to_list(), [0.08])

    def test_logical_plan_round_trips_serializable_payload(self) -> None:
        plan = macro_plan_for_query("q3_u", AWS_QUERY_SPEC)
        payload = logical_plan_to_dict(plan)

        parsed = logical_plan_from_dict(payload)

        self.assertEqual(logical_plan_to_dict(parsed), payload)

    def test_logical_plan_from_dict_rejects_unknown_output(self) -> None:
        payload = logical_plan_to_dict(macro_plan_for_query("q1", AWS_QUERY_SPEC))
        payload["outputs"] = ["missing.node"]

        with self.assertRaisesRegex(ValueError, "unknown nodes"):
            logical_plan_from_dict(payload)

    def test_logical_plan_from_dict_rejects_non_topological_input(self) -> None:
        payload = logical_plan_to_dict(macro_plan_for_query("q1", AWS_QUERY_SPEC))
        payload["nodes"][0]["inputs"] = ["future.node"]

        with self.assertRaisesRegex(ValueError, "non-topological"):
            logical_plan_from_dict(payload)

    def test_logical_plan_from_dict_rejects_unsupported_operator(self) -> None:
        payload = logical_plan_to_dict(macro_plan_for_query("q1", AWS_QUERY_SPEC))
        payload["nodes"][0]["operator"] = "unknown_operator"

        with self.assertRaisesRegex(ValueError, "Unsupported IR operator"):
            logical_plan_from_dict(payload)


if __name__ == "__main__":
    unittest.main()
