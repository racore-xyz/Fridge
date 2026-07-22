from fridge.benchmarks import model_benchmarks


def test_reported_values_match_source_snapshot():
    iced = model_benchmarks("iced")
    qsp = model_benchmarks("qsp")
    assert iced["results"]["mmlu_accuracy_5shot"] == 47.59
    assert iced["results"]["hellaswag_normalized_accuracy"] == 52.18
    assert qsp["results"]["mmlu_accuracy_0shot"] == 22.95
    assert qsp["results"]["gsm8k_exact_match_5shot"] == 0.0

