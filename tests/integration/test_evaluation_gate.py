from mlb_predictor.modeling.evaluate import (
    Evaluation,
    parity_gate,
    performance_gate,
    reproducibility_gate,
)


def _evaluation(
    *, model_loss: float, baseline_loss: float, game_pks: tuple[int, ...] = (10, 20)
) -> Evaluation:
    return Evaluation(
        game_pks=game_pks,
        labels=(0, 1),
        probabilities=(0.25, 0.75),
        baseline_probability=0.5,
        model_log_loss=model_loss,
        baseline_log_loss=baseline_loss,
    )


def test_performance_gate_accepts_exact_relative_threshold_only() -> None:
    baseline_loss = 0.8

    exact = performance_gate(
        _evaluation(model_loss=baseline_loss * 0.99, baseline_loss=baseline_loss)
    )
    above = performance_gate(
        _evaluation(model_loss=baseline_loss * 0.99 + 1e-12, baseline_loss=baseline_loss)
    )

    assert exact.accepted is True
    assert exact.reason is None
    assert above.accepted is False
    assert above.reason == "HOLDOUT_PERFORMANCE_FAILED"


def test_reproducibility_gate_rejects_rowset_and_loss_mismatches() -> None:
    first = _evaluation(model_loss=0.4, baseline_loss=0.6)

    rowset_mismatch = reproducibility_gate(
        first,
        _evaluation(model_loss=0.4, baseline_loss=0.6, game_pks=(10, 21)),
        first_model_sha256="a" * 64,
        second_model_sha256="a" * 64,
    )
    loss_mismatch = reproducibility_gate(
        first,
        _evaluation(model_loss=0.400002, baseline_loss=0.6),
        first_model_sha256="a" * 64,
        second_model_sha256="a" * 64,
    )

    assert rowset_mismatch.accepted is False
    assert rowset_mismatch.reason == "HOLDOUT_REPRODUCIBILITY_ROWSET_MISMATCH"
    assert loss_mismatch.accepted is False
    assert loss_mismatch.reason == "HOLDOUT_REPRODUCIBILITY_FAILED"


def test_parity_gate_rejects_length_numeric_and_nonfinite_mismatches() -> None:
    length = parity_gate((0.2,), (0.2, 0.3))
    mismatch = parity_gate((0.2,), (0.2 + 1.1e-12,))
    nonfinite = parity_gate((0.2,), (float("nan"),))

    assert length.accepted is False
    assert length.reason == "MODEL_PARITY_LENGTH_MISMATCH"
    assert mismatch.accepted is False
    assert mismatch.reason == "MODEL_PARITY_FAILED"
    assert nonfinite.accepted is False
    assert nonfinite.reason == "MODEL_PARITY_FAILED"
