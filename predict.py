"""
predict.py
==========
Command-line and programmatic interface for scoring a *new* patient's
biomarkers with the trained TAN sepsis model produced by ``main.py``.

Usage (CLI)
-----------
    python predict.py --temperature 39.2 --systolic 88 --diastolic 55 \\
        --heart-rate 118 --wbc 15.4 --lactate 3.1

Usage (programmatic)
---------------------
    from predict import predict_sepsis_risk

    result = predict_sepsis_risk(
        temperature_c=39.2, bp_systolic=88, bp_diastolic=55,
        heart_rate=118, wbc_count=15.4, lactate_mmol_l=3.1,
    )
    print(result)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd

import config
from preprocessing import discretize_features
from tan_model import TANModel
from utils import get_logger, load_artifact

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Structured output of a single-patient sepsis risk prediction."""

    probability_of_sepsis: float
    prediction: str
    confidence: float

    def __str__(self) -> str:  # pragma: no cover - display only
        return (
            f"Probability of Sepsis : {self.probability_of_sepsis:.1%}\n"
            f"Prediction             : {self.prediction}\n"
            f"Confidence             : {self.confidence:.1%}"
        )


def _load_trained_artifacts() -> tuple[TANModel, dict, list[str]]:
    """Load the persisted TAN model, bin edges and selected-feature list.

    Returns:
        A tuple of ``(model, bin_edges, selected_features)``.

    Raises:
        FileNotFoundError: If ``main.py`` has not been run yet to train
            and persist the model artifacts.
    """
    model = load_artifact(config.MODEL_ARTIFACT_PATH)
    bin_edges = load_artifact(config.BIN_EDGES_ARTIFACT_PATH)
    selected_features = load_artifact(config.FEATURE_LIST_ARTIFACT_PATH)
    return model, bin_edges, selected_features


def predict_sepsis_risk(
    temperature_c: float,
    bp_systolic: float,
    bp_diastolic: float,
    heart_rate: float,
    wbc_count: float,
    lactate_mmol_l: float,
) -> PredictionResult:
    """Predict sepsis risk for a single new patient.

    Args:
        temperature_c: Body temperature in Celsius.
        bp_systolic: Systolic blood pressure (mmHg).
        bp_diastolic: Diastolic blood pressure (mmHg).
        heart_rate: Heart rate (beats per minute).
        wbc_count: White blood cell count (x10^9/L).
        lactate_mmol_l: Serum lactate (mmol/L).

    Returns:
        A :class:`PredictionResult` with the sepsis probability,
        categorical prediction and model confidence.

    Raises:
        FileNotFoundError: If the model has not been trained yet.
        ValueError: If any input value is outside a physiologically
            plausible range (see :data:`config.VALID_RANGES`).
    """
    raw_values = {
        "Temperature_C": temperature_c,
        "BP_Systolic": bp_systolic,
        "BP_Diastolic": bp_diastolic,
        "Heart_Rate": heart_rate,
        "WBC_Count": wbc_count,
        "Lactate_mmol_L": lactate_mmol_l,
    }
    _validate_inputs(raw_values)

    model, bin_edges, selected_features = _load_trained_artifacts()

    patient_df = pd.DataFrame([raw_values])[selected_features]
    patient_disc, _ = discretize_features(
        patient_df, selected_features, bin_edges=bin_edges
    )

    proba = model.predict_proba(patient_disc)[0]
    probability_of_sepsis = float(proba[1])
    prediction = "SEPSIS RISK" if probability_of_sepsis >= 0.5 else "LOW RISK"
    confidence = float(max(proba))

    logger.info(
        "Prediction for patient input %s -> P(sepsis)=%.3f, prediction=%s",
        raw_values, probability_of_sepsis, prediction,
    )

    return PredictionResult(
        probability_of_sepsis=probability_of_sepsis,
        prediction=prediction,
        confidence=confidence,
    )


def _validate_inputs(values: dict[str, float]) -> None:
    """Validate that all input biomarkers are physiologically plausible.

    Args:
        values: Mapping of biomarker name -> value.

    Raises:
        ValueError: If any value falls outside
            :data:`config.VALID_RANGES`.
    """
    for name, value in values.items():
        low, high = config.VALID_RANGES.get(name, (float("-inf"), float("inf")))
        if not (low <= value <= high):
            raise ValueError(
                f"'{name}'={value} is outside the physiologically plausible "
                f"range [{low}, {high}]. Please double-check the input."
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for standalone execution.

    Returns:
        A configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Predict sepsis risk for a new patient using the "
                    "trained TAN Clinical Decision Support System."
    )
    parser.add_argument("--temperature", type=float, required=True,
                         help="Body temperature in Celsius, e.g. 39.2")
    parser.add_argument("--systolic", type=float, required=True,
                         help="Systolic blood pressure (mmHg), e.g. 88")
    parser.add_argument("--diastolic", type=float, required=True,
                         help="Diastolic blood pressure (mmHg), e.g. 55")
    parser.add_argument("--heart-rate", type=float, required=True,
                         help="Heart rate (bpm), e.g. 118")
    parser.add_argument("--wbc", type=float, required=True,
                         help="White blood cell count (x10^9/L), e.g. 15.4")
    parser.add_argument("--lactate", type=float, required=True,
                         help="Serum lactate (mmol/L), e.g. 3.1")
    return parser


def main() -> None:
    """CLI entry point: parse arguments, run prediction, print result."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    try:
        result = predict_sepsis_risk(
            temperature_c=args.temperature,
            bp_systolic=args.systolic,
            bp_diastolic=args.diastolic,
            heart_rate=args.heart_rate,
            wbc_count=args.wbc,
            lactate_mmol_l=args.lactate,
        )
    except FileNotFoundError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc
    except ValueError as exc:
        logger.error("Invalid input: %s", exc)
        raise SystemExit(1) from exc

    print("\n=== Sepsis Risk Prediction ===")
    print(result)
    print("===============================\n")


if __name__ == "__main__":
    main()
