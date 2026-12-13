"""Phase 2 tests: configuration and runtime data bootstrap."""

import json

import pytest

from backend import config


@pytest.fixture
def temp_data_dir(tmp_path, monkeypatch):
    """Point every data path at a temporary folder so real data is untouched."""
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "SLOTS_PATH", data_dir / "slots.json")
    monkeypatch.setattr(config, "BOOKINGS_PATH", data_dir / "bookings.json")
    return data_dir


def test_ensure_data_files_copies_starter_data(temp_data_dir):
    config.ensure_data_files()

    starter_slots = json.loads((config.STARTER_DATA_DIR / "slots.json").read_text())
    runtime_slots = json.loads((temp_data_dir / "slots.json").read_text())
    assert runtime_slots == starter_slots
    assert json.loads((temp_data_dir / "bookings.json").read_text()) == {"bookings": []}


def test_ensure_data_files_does_not_overwrite_existing_bookings(temp_data_dir):
    config.ensure_data_files()
    (temp_data_dir / "bookings.json").write_text('{"bookings": [{"ref": "X"}]}')

    config.ensure_data_files()

    assert "X" in (temp_data_dir / "bookings.json").read_text()


def test_reset_restores_starter_slots(temp_data_dir):
    config.ensure_data_files()
    (temp_data_dir / "slots.json").write_text("{}")

    config.reset_data_files()

    assert json.loads((temp_data_dir / "slots.json").read_text())["slots"]


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(config.MissingAPIKeyError, match=".env"):
        config.require_groq_api_key()


def test_starter_files_are_present():
    for name in ("knowledge_base.md", "slots.json"):
        assert (config.STARTER_DATA_DIR / name).exists()


def test_knowledge_base_is_read_from_starter_data_directly():
    assert config.KNOWLEDGE_BASE_PATH == config.STARTER_DATA_DIR / "knowledge_base.md"


def test_new_starter_slots_are_merged_without_reopening_taken_ones(temp_data_dir, tmp_path, monkeypatch):
    config.ensure_data_files()
    working = json.loads((temp_data_dir / "slots.json").read_text())
    working["slots"][0]["available"] = False  # S01 was booked
    (temp_data_dir / "slots.json").write_text(json.dumps(working))

    starter_dir = tmp_path / "starter"
    starter_dir.mkdir()
    starter = json.loads((config.STARTER_DATA_DIR / "slots.json").read_text())
    starter["slots"].append({"id": "S14", "date": "2027-01-16", "day": "Saturday", "time": "11:00", "available": True})
    (starter_dir / "slots.json").write_text(json.dumps(starter))
    monkeypatch.setattr(config, "STARTER_DATA_DIR", starter_dir)

    config.ensure_data_files()

    merged = {s["id"]: s["available"] for s in json.loads((temp_data_dir / "slots.json").read_text())["slots"]}
    assert merged["S14"] is True    # new slot appears
    assert merged["S01"] is False   # booked slot stays booked


def test_all_configured_groq_keys_are_used_in_order(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "key-one")
    monkeypatch.setenv("GROQ_API_KEY_2", "key-two")
    monkeypatch.setenv("GROQ_API_KEY_3", "key-one")  # duplicates are ignored
    for n in range(4, 10):
        monkeypatch.delenv(f"GROQ_API_KEY_{n}", raising=False)
    assert config.get_groq_api_keys() == ["key-one", "key-two"]


def test_no_groq_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(config.MissingAPIKeyError):
        config.get_groq_api_keys()
