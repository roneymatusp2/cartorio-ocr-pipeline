from cartorio_ocr.evaluation import character_error_rate
from cartorio_ocr.registry_schema import RegistryExtraction, RegistryRecord


def test_registry_schema_defaults_to_human_review():
    extraction = RegistryExtraction(
        source_filename="livro-1.pdf",
        transcription="Registro manuscrito",
        records=[RegistryRecord()],
    )

    assert extraction.records[0].needs_human_review is True
    assert extraction.records[0].primary_name.confidence == 0.0


def test_character_error_rate_detects_difference():
    assert character_error_rate("cartorio", "cartorio") == 0.0
    assert character_error_rate("cartorio", "cartario") > 0.0
