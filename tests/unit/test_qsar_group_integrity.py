import pandas as pd
import pytest

from cs_copilot.tools.prediction.qsar_splitters import (
    InvalidPredictionInputError,
    _group_balanced_split_payload,
    build_qsar_split_payload,
)


def test_skewed_groups_remain_disjoint_and_fill_all_partitions():
    groups = ["large"] * 95 + ["small"] * 4 + ["single"]
    options = {
        "split_type": "scaffold_balanced",
        "split_sizes": [0.8, 0.1, 0.1],
        "random_state": 42,
    }
    first = _group_balanced_split_payload(groups, **options)
    assert _group_balanced_split_payload(groups, **options) == first
    by_group = {}
    allocated = []
    for part in ("train", "val", "test"):
        assert first[0][part]
        for row in first[0][part]:
            allocated.append(row)
            group = groups[row]
            assert by_group.setdefault(group, part) == part
    assert sorted(allocated) == list(range(len(groups)))


def test_grouped_holdout_reports_insufficient_distinct_scaffolds():
    frame = pd.DataFrame({"smiles": ["c1ccccc1"] * 12, "logS": list(range(12))})
    with pytest.raises(InvalidPredictionInputError, match="at least 3 distinct groups"):
        build_qsar_split_payload(
            df=frame,
            split_type="scaffold_balanced",
            split_sizes=[0.8, 0.1, 0.1],
            random_state=7,
            smiles_column="smiles",
        )
