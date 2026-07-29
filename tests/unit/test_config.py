import math

import pytest

from mlb_predictor.config import (
    ApiConfig,
    PredictorConfig,
    canonical_json,
    config_hash,
    load_config,
)
from mlb_predictor.errors import ConfigurationError


def test_load_config_rejects_unknown_keys_and_wrong_scalar_types(tmp_path) -> None:
    unknown = tmp_path / "unknown.toml"
    unknown.write_text("holdout_season = 2025\nunexpected = true\n")
    with pytest.raises(ConfigurationError, match="unknown root configuration key"):
        load_config(unknown)

    wrong_type = tmp_path / "wrong-type.toml"
    wrong_type.write_text("holdout_season = true\n")
    with pytest.raises(ConfigurationError, match="holdout_season must be an integer"):
        load_config(wrong_type)


def test_load_config_applies_only_sealed_defaults(tmp_path) -> None:
    path = tmp_path / "predictor.toml"
    path.write_text(
        """
        holdout_season = 2025

        [api]
        base_url = "https://example.test/api"

        [features]
        canonical_timezone = "America/New_York"

        [model]
        random_state = 7
        """
    )

    config = load_config(path)

    assert config.api.base_url == "https://example.test/api"
    assert config.api.retry.max_retries == 3
    assert config.features.schema_version == 1
    assert config.model.random_state == 7
    assert config.included_game_types == ("R", "F", "D", "L", "W")
    assert config.excluded_game_types == ("S", "E", "A")


def test_config_hash_is_canonical_and_changes_with_configuration() -> None:
    config = PredictorConfig()
    same_config = PredictorConfig()
    changed_config = PredictorConfig(model=config.model.__class__(random_state=99))

    assert config_hash(config) == config.sha256 == config_hash(same_config)
    assert config_hash(changed_config) != config_hash(config)
    assert canonical_json({"z": 1, "a": [True, "é"]}) == b'{"a":[true,"\xc3\xa9"],"z":1}'


def test_canonical_json_rejects_non_finite_numbers() -> None:
    with pytest.raises(ConfigurationError, match="non-finite"):
        canonical_json({"epsilon": math.nan})


def test_api_config_allows_only_https_or_explicit_loopback_http() -> None:
    assert (
        ApiConfig(base_url="http://127.0.0.1:8080/api/v1").base_url
        == "http://127.0.0.1:8080/api/v1"
    )
    assert (
        ApiConfig(base_url="http://localhost:8080/api/v1").base_url
        == "http://localhost:8080/api/v1"
    )

    with pytest.raises(ConfigurationError, match="HTTPS or explicit loopback"):
        ApiConfig(base_url="http://example.test/api/v1")
    with pytest.raises(ConfigurationError, match="HTTPS or explicit loopback"):
        ApiConfig(base_url="http://user@127.0.0.1:8080/api/v1")
