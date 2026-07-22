from fridge.cli import main


def test_offline_inspection_needs_no_ml_dependencies(capsys):
    assert main(["inspect", "--model", "qsp", "--offline"]) == 0
    output = capsys.readouterr().out
    assert "QSP22M-FRIDGEv3" in output
    assert "42438784" in output


def test_evaluation_defaults_to_dry_run(capsys):
    assert main(["evaluate", "--model", "iced", "--device", "cpu"]) == 0
    output = capsys.readouterr().out
    assert "Dry-run only" in output
    assert "revision=49ce09a7723d2fea31e5987f5101d71888f32e5f" in output

