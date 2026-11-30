"""부품·정답 기간 분리, 원천 의미, ID 전용 배정의 회귀 테스트."""

from dataclasses import replace
import hashlib
import json

import pytest

from modeling_module.data_loader.temporal import add_period
from modeling_module.models.Chronos2.training.contracts import (
    Chronos2DataContract, Chronos2SplitContract, ForecastPartition, ForecastWindow,
    SeriesKey, make_split_contract, manifest_sha256,
)


def source_contract(**changes):
    return Chronos2DataContract(source_id="synthetic", source_sha256="a" * 64,
                               provenance="synthetic", zero_semantics="observed_zero", **changes)


def split_contract():
    return Chronos2SplitContract(
        ForecastPartition((SeriesKey(("A",)),), 202301, 202452),
        ForecastPartition((SeriesKey(("B",)),), 202501, 202527),
        ForecastPartition((SeriesKey(("C",)),), 202528, 202602))


def test_zero_meaning_and_provenance_require_explicit_confirmation():
    unknown = Chronos2DataContract("snapshot", "a" * 64)
    with pytest.raises(ValueError, match="확인"):
        unknown.assert_semantics_confirmed()
    source_contract().assert_semantics_confirmed()
    with pytest.raises(ValueError, match="마스크"):
        replace(unknown, zero_semantics="explicit_mask")
    replace(unknown, zero_semantics="explicit_mask", observed_mask_column="observed", provenance="user_provided").assert_semantics_confirmed()


@pytest.mark.parametrize("changes", [
    {"source_id": ""}, {"source_sha256": "x"}, {"series_columns": ()},
    {"time_column": "oper_part_no"}, {"target_column": "demand_dt"},
    {"provenance": "production_verified_automatically"}, {"zero_semantics": "fill_all_missing_with_zero"},
])
def test_invalid_data_contract_rejected(changes):
    with pytest.raises((TypeError, ValueError)):
        replace(source_contract(), **changes)


@pytest.mark.parametrize("key", [(), ("",), (1,), "A"])
def test_invalid_series_keys_rejected(key):
    with pytest.raises(ValueError):
        SeriesKey(key)


def test_window_calendar_and_target_cutoff_are_strict():
    window = ForecastWindow(SeriesKey(("B",)), 202501)
    split = split_contract()
    split.validate_window("validation", window)
    assert window.context_weeks(52)[-1] == 202452
    assert window.target_weeks(27) == tuple(add_period(202501, i, "weekly") for i in range(27))
    assert ForecastWindow(window.series, 202101).context_weeks(1) == (202053,)
    with pytest.raises(ValueError, match="cutoff"):
        split.validate_window("validation", ForecastWindow(window.series, 202502))
    with pytest.raises(ValueError, match="분할"):
        split.validate_window("train", window)
    with pytest.raises(ValueError, match="중복"):
        split.validate_windows([("validation", window), ("validation", window)])


def test_parts_and_target_periods_cannot_overlap():
    split = split_contract()
    with pytest.raises(ValueError, match="부품 ID"):
        replace(split, test=replace(split.test, series=split.train.series))
    with pytest.raises(ValueError, match="기간"):
        replace(split, validation=replace(split.validation, target_start=202452))
    with pytest.raises(ValueError, match="horizon"):
        replace(split, test=replace(split.test, target_end=202552))
    with pytest.raises(ValueError):
        ForecastPartition((SeriesKey(("X",)),), 202553, 202601)


def test_composite_keys_are_explicit_and_manifest_hash_is_reproducible():
    split = split_contract()
    source = source_contract()
    first = split.manifest(source)
    second = json.loads(json.dumps(first))
    digest = second.pop("manifest_sha256")
    assert digest == manifest_sha256(second) and first == split.manifest(source)
    assert first["normalization_scope"] == first["pattern_classification_scope"] == "context_only"
    assert not first["quantity_and_window_quality_validated"] and not first["training_executed"]
    with pytest.raises(ValueError, match="식별값"):
        split.manifest(replace(source, series_columns=("company_cd", "oper_part_no")))
    assert SeriesKey(("COMPANY_A", "PART_001")) != SeriesKey(("COMPANY_B", "PART_001"))


def test_hash_split_is_70_15_15_and_keeps_prior_evaluation_out_of_test():
    keys = [SeriesKey((f"PART_{i:03d}",)) for i in range(100)]
    excluded = keys[:40]
    split = make_split_contract(source_contract(), keys, 201801, 202544, excluded_from_test=excluded)
    assert [len(getattr(split, name).series) for name in ("train", "validation", "test")] == [70, 15, 15]
    assert set(split.test.series).isdisjoint(excluded)
    assert (split.train.target_end, split.validation.target_start, split.validation.target_end,
            split.test.target_start, split.test.target_end) == (202442, 202443, 202517, 202518, 202544)
    assert make_split_contract(source_contract(), reversed(keys), 201801, 202544, excluded_from_test=excluded) == split
    assert make_split_contract(source_contract(), keys, 201801, 202544, excluded_from_test=excluded, seed=43) != split
    with pytest.raises(ValueError, match="후보"):
        make_split_contract(source_contract(), keys, 201801, 202544, excluded_from_test=keys)
    with pytest.raises(ValueError, match="SeriesKey"):
        make_split_contract(source_contract(), keys, 201801, 202544, excluded_from_test=["PART_001"])


def test_source_fingerprint_changes_manifest_but_not_id_only_split():
    keys = [SeriesKey((f"PART_{index:03d}",)) for index in range(20)]
    manifests = []
    for quantity in (10, 99_999):
        payload = json.dumps(
            [(key.values[0], 202544, quantity) for key in keys]
        ).encode()
        source = replace(source_contract(), source_sha256=hashlib.sha256(payload).hexdigest())
        split = make_split_contract(source, keys, 201801, 202544, excluded_from_test=keys[:2])
        manifests.append(split.manifest(source))

    first, changed = manifests
    assert first["split"] == changed["split"]
    assert first["source"]["source_sha256"] != changed["source"]["source_sha256"]
    assert first["manifest_sha256"] != changed["manifest_sha256"]
    assert changed["semantics_confirmed"] and changed["missing_fill"] == "never_implicit_zero"
    assert not changed["quantity_and_window_quality_validated"]
    assert not changed["training_executed"]


def test_unconfirmed_semantics_are_not_reported_as_confirmed_in_manifest():
    source = Chronos2DataContract("snapshot", "a" * 64)
    manifest = split_contract().manifest(source)
    assert not manifest["semantics_confirmed"]
    assert not manifest["quantity_and_window_quality_validated"]
    assert not manifest["training_executed"]


@pytest.mark.parametrize("keys", [(), (SeriesKey(("A",)),) * 8])
def test_split_rejects_empty_or_duplicate_identities(keys):
    with pytest.raises(ValueError, match="비어 있거나 중복"):
        make_split_contract(source_contract(), keys, 201801, 202544)


def test_split_rejects_too_few_parts_or_mismatched_id_width():
    keys = [SeriesKey((f"PART_{index:03d}",)) for index in range(10)]
    with pytest.raises(ValueError, match="부품 수"):
        make_split_contract(source_contract(), keys[:6], 201801, 202544)
    with pytest.raises(ValueError, match="식별값 수"):
        make_split_contract(source_contract(series_columns=("company", "part")), keys, 201801, 202544)
