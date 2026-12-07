"""flatten_config and the shipped default configs. CPU only, no data access."""

from hydra import compose, initialize_config_dir

from channel_mixer.config_utils import flatten_config, get_config_path


def _flat(*overrides, extraction=False):
    with initialize_config_dir(config_dir=get_config_path(), version_base=None):
        cfg = compose("config", overrides=["paths=example", *overrides])
    return vars(flatten_config(cfg, extraction=extraction))


def test_missing_mandatory_values_are_left_out():
    flat = _flat()
    assert "???" not in flat.values()
    # data.image_path and training.project_name are ??? in the defaults.
    assert "image_path" not in flat
    assert "project_name" not in flat


def test_extraction_section_is_only_merged_on_request():
    overrides = (
        "training.checkpoint_path=auto",
        "extraction.checkpoint_path=/x/model.ckpt",
        "data.include_labels=three_classes",
    )
    flat = _flat(*overrides)
    assert flat["checkpoint_path"] == "auto"
    assert flat["include_labels"] == "three_classes"
    assert "data_partition" not in flat

    flat = _flat(*overrides, extraction=True)
    assert flat["checkpoint_path"] == "/x/model.ckpt"
    assert flat["include_labels"] is False  # extraction.include_labels
    assert flat["data_partition"] == "merged"


def test_missing_extraction_checkpoint_keeps_the_training_checkpoint():
    assert _flat(extraction=True)["checkpoint_path"] is None
    flat = _flat("training.checkpoint_path=auto", extraction=True)
    assert flat["checkpoint_path"] == "auto"


def test_bsccm_data_config_composes_without_a_cache_path():
    flat = _flat("data=bsccm")
    assert flat["image_path"] == "/path/to/data/BSCCM"
    assert flat["cache_path"] is None


def test_bsccm_data_config_uses_the_configured_cache_path():
    flat = _flat("data=bsccm", "+paths.dataset_cache_paths.bsccm=/x/cache")
    assert flat["cache_path"] == "/x/cache"
