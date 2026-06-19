from openclaw_minicpm_adapter.models import (
    advertised_model_ids,
    resolve_client_model,
)


def test_resolve_awq_alias_to_canonical():
    canonical = "openbmb/MiniCPM-o-4_5"
    assert resolve_client_model("openbmb/MiniCPM-o-4_5-awq", canonical) == canonical


def test_advertised_models_include_aliases():
    canonical = "openbmb/MiniCPM-o-4_5"
    ids = advertised_model_ids(canonical)
    assert canonical in ids
    assert "openbmb/MiniCPM-o-4_5-awq" in ids
