"""Aggregate saved and in-memory fold metrics without losing threshold points."""
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from numbers import Real


def _point_key(key, context):
    """Give numeric keys the same exact representation before/after JSON loading."""
    if isinstance(key, bool) or not isinstance(key, (str, Real, Decimal)):
        raise ValueError(f"{context}: unsupported metric point key {key!r}")
    try:
        number = Decimal(str(key))
    except InvalidOperation:
        # Non-numeric labels, e.g. top_1, are part of the public metric format.
        return str(key)
    if not number.is_finite():
        raise ValueError(f"{context}: non-finite metric point key {key!r}")
    if not number:
        return "0.0"
    # Fixed-point formatting preserves every decimal digit without merging
    # distinct thresholds via float() or Decimal.normalize().
    text = format(number, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if "." in text else text + ".0"


def _normalise_points(points, context):
    if not isinstance(points, Mapping):
        raise ValueError(f"{context}: expected a mapping of metric points to values")
    normalised = {}
    for key, value in points.items():
        canonical = _point_key(key, context)
        if canonical in normalised:
            raise ValueError(f"{context}: duplicate metric point aliases for {canonical!r}")
        normalised[canonical] = value
    return normalised


def mean_fold_metrics(results: list[dict]) -> dict:
    """Average every fold equally, accepting JSON-string and numeric point keys.

    Different metric/threshold grids are incompatible experiments, not missing
    values to omit or replace with zero. Predictions retain the historical
    first-fold behavior; complete predictions remain in the per-fold outputs.
    """
    if not results:
        return {}
    metrics = set(results[0]) - {"predictions"}
    normalised = []
    for index, result in enumerate(results):
        observed = set(result) - {"predictions"}
        if observed != metrics:
            raise ValueError(
                f"Cannot average fold metrics: result {index} has different metrics "
                f"(missing={sorted(metrics - observed)}, extra={sorted(observed - metrics)})."
            )
        normalised.append(
            {
                metric: _normalise_points(result[metric], f"Result {index}, metric {metric!r}")
                for metric in metrics
            }
        )
        for metric in metrics:
            expected = set(normalised[0][metric])
            observed = set(normalised[index][metric])
            if observed != expected:
                raise ValueError(
                    f"Cannot average fold metrics: result {index}, metric {metric!r} "
                    f"has a different point/threshold grid "
                    f"(missing={sorted(expected - observed)}, extra={sorted(observed - expected)}). "
                    "Recalculate the saved predictions on a common grid before averaging."
                )
    mean = {}
    for metric in results[0]:
        if metric == "predictions":
            mean[metric] = results[0][metric]
        else:
            mean[metric] = {
                key: round(sum(result[metric][key] for result in normalised) / len(results), 4)
                for key in normalised[0][metric]
            }
    return mean
