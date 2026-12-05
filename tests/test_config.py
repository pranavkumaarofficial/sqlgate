from sqlgate.config import load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["generation"]["n_candidates"] == 5
    assert cfg["paths"]["bird_root"].is_absolute()
