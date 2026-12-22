from knowledge_assistant.evaluation.quality import citation_metrics, token_f1


def test_token_f1_rewards_reference_overlap_and_handles_empty_answers():
    assert token_f1("Full-time staff receive 20 paid days", "Employees receive 20 paid days") > 0.5
    assert token_f1("", "reference") == 0
    assert token_f1("", "") == 1


def test_citation_metrics_map_citation_ids_to_source_filenames():
    scores = citation_metrics(
        "The rule is described in [S2].",
        [r"D:\\docs\\other.md", r"D:\\docs\\policy.md"],
        {"policy.md"},
    )

    assert scores == {"citation_validity": 1.0, "relevant_citation_recall": 1.0}


def test_citation_metrics_flags_missing_or_invalid_citations():
    scores = citation_metrics("Unsupported answer [S3].", ["policy.md"], {"policy.md"})

    assert scores == {"citation_validity": 0.0, "relevant_citation_recall": 0.0}
