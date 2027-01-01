import getpass
import json
import platform

import pytest
import records

STORED = sorted(path.stem for path in records.FOLDER.glob("*.json"))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "FOLDER", tmp_path)
    return tmp_path


def test_record_says_how_it_was_produced(folder):
    records.write("example", 0, {"error": 0.1})
    record = records.read("example")
    assert record["data"] == {"error": 0.1}
    assert record["seed"] == 0
    assert record["versions"].keys() == {"python", "numpy", "scipy"}
    assert record["hardware"].keys() == {"processor", "cores", "memory_gib", "system"}
    assert all(record["versions"].values()) and all(record["hardware"].values())


def test_numbers_of_a_list_stay_on_one_line(folder):
    data = {"points": [0.5, -1e-20, 3], "name": "a"}
    records.write("example", None, data)
    assert records.read("example")["data"] == data
    assert '"points": [0.5, -1e-20, 3],\n' in (folder / "example.json").read_text()


@pytest.mark.parametrize("key", ["seed", "versions", "hardware"])
def test_file_without_its_origin_is_rejected(folder, key):
    records.write("example", 0, {})
    path = folder / "example.json"
    record = json.loads(path.read_text())
    del record[key]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=f"does not record its {key}"):
        records.read("example")


def test_record_names_neither_the_computer_nor_its_user(folder):
    records.write("example", 0, {})
    text = (folder / "example.json").read_text()
    assert platform.node() not in text
    assert getpass.getuser() not in text


@pytest.mark.parametrize("name", STORED)
def test_every_stored_file_says_how_it_was_produced(name):
    records.read(name)
