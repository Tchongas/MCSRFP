import pandas as pd
import pytest

from mcsrfp.data.protocol import check_leakage, make_protocol
from test_protocol import _manifest


@pytest.fixture()
def good():
    man = _manifest()
    res = make_protocol(man, protocol="grouped", min_runs=20, k=5, seed=42)
    return man, res["players"], res["runs"]


def test_built_protocol_is_clean(good):
    check_leakage(*good)  # must not raise


def test_leaky_split_two_roles_fails(good):
    man, players, runs = good
    extra = players[players.fold == 0].head(1).copy()
    extra["role"] = "casual"
    leaky = pd.concat([players, extra], ignore_index=True)
    with pytest.raises(ValueError, match="two roles"):
        check_leakage(man, leaky, runs)


def test_leaky_split_unknown_in_training_fails(good):
    man, players, runs = good
    leaky = runs.copy()
    q = leaky[(leaky.fold == 0) & (leaky.role == "query")].index[0]
    leaky.loc[q, "role"] = "train"
    with pytest.raises(ValueError, match="unknown-role|two roles|roles in a fold"):
        check_leakage(man, players, leaky)


def test_leaky_split_probe_seed_in_gallery_fails(good):
    man, players, runs = good
    # pretend a probe run is a gallery run on the same seed
    man2 = man.copy()
    probe = runs[(runs.fold == 0) & (runs.role == "probe")].iloc[0]
    man2.loc[man2.run_id == probe.run_id, "seed_key"] = \
        man2[man2.run_id == runs[(runs.fold == 0) & (runs.role == "train")].iloc[0].run_id].seed_key.iloc[0]
    with pytest.raises(ValueError, match="shared between gallery and probe"):
        check_leakage(man2, players, runs)


def test_leaky_split_recording_hash_shared_fails(good):
    man, players, runs = good
    man2 = man.copy()
    probe = runs[(runs.fold == 0) & (runs.role == "probe")].iloc[0]
    man2.loc[man2.run_id == probe.run_id, "index_record_sha256"] = \
        man2[man2.run_id == runs[(runs.fold == 0) & (runs.role == "train")].iloc[0].run_id].index_record_sha256.iloc[0]
    with pytest.raises(ValueError, match="shared between gallery and probe"):
        check_leakage(man2, players, runs)
