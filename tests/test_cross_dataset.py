"""External validation uses corresponding compression levels and source-only fitting."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

cross_dataset = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/cross_dataset.py"))
DFD = cross_dataset["DFD"]


def test_replication_joins_same_feature_and_compression():
    columns = ["method", "compression", "feature", "family", "d_av_video", "supported"]
    ffpp = pd.DataFrame([
        ("Deepfakes", "c23", "f1", "colour", 0.6, True),
        ("Deepfakes", "c23", "f2", "colour", -0.2, True),
        ("Deepfakes", "c23", "f3", "colour", 0.3, False),
        ("Deepfakes", "c40", "f1", "colour", 0.6, True),
    ], columns=columns)
    dfd = pd.DataFrame([
        (DFD, "c40", "f1", "colour", -0.6, True),
        (DFD, "c23", "f1", "colour", 0.4, True),
        (DFD, "c23", "f2", "colour", -0.1, False),
        (DFD, "c23", "f3", "colour", 0.2, True),
    ], columns=columns)
    results = cross_dataset["replication"](ffpp, dfd).set_index("compression")
    c23, c40 = results.loc[["c23", "c40"]].to_dict("records")
    assert c23["n_supported_ffpp"] == 2
    assert c23["same_sign_share"] == 1
    assert c23["replicated_share"] == 0.5
    assert c40["replicated_n"] == 0


@pytest.mark.parametrize("model", ["logreg", "best_single"])
def test_transfer_keeps_test_scores_independent_of_other_test_rows(model):
    train = np.array([[-2., 2.], [2., -2.], [-1., -2.], [1., 2.]])
    labels = np.array([0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1])
    first_rows = np.array([[-1.5, 0.], [1.5, 0.]])
    shifted_test = np.vstack([first_rows, [100., 0.], [250., 0.]])
    config = {"Cs": [1.0], "max_iter": 100}
    fit_score = cross_dataset["_fit_score"]
    a, _ = fit_score(train, labels, groups, first_rows, model, config, 1)
    b, _ = fit_score(train, labels, groups, shifted_test, model, config, 1)
    np.testing.assert_allclose(a, b[:2])
    assert a[0] < a[1]
