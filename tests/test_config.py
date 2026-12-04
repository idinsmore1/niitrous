from __future__ import annotations

import json
import pickle

import pytest

import niitrous as nit


def test_defaults_match_dicom2nifti():
    s = nit.Settings()
    assert s.strict and s.validate_slicecount and s.validate_orthogonal
    assert not s.validate_instance_number and not s.resample and not s.read_force
    assert s.orientation == "RAS"
    assert s.sidecar and s.sidecar_per_instance and not s.sidecar_deidentify
    assert not s.reference_dicom
    assert s.sidecar_exclude == []
    assert s.output_naming == "{series_number}_{series_description_normalized}"


def test_every_field_is_readable_and_documented_in_the_stub():
    s = nit.Settings()
    assert set(nit.Settings.fields()) == set(s.to_dict())
    for name in nit.Settings.fields():
        getattr(s, name)
    stub = (nit.config.__file__.rsplit("/", 1)[0]) + "/_core.pyi"
    text = open(stub).read()
    for name in nit.Settings.fields():
        assert f"    {name}: " in text, f"{name} missing from _core.pyi"


def test_missing_file_gives_defaults(settings_file):
    assert not settings_file.exists()
    assert nit.config.path() == settings_file
    assert nit.config.load() == nit.Settings()


def test_file_overrides_defaults(settings_file):
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"orientation": "LAS", "validate_orthogonal": False}))
    s = nit.config.load()
    assert s.orientation == "LAS"
    assert s.validate_orthogonal is False
    assert s.gzip_level == 6
    assert repr(s) == "Settings(validate_orthogonal=False, orientation='LAS')"


def test_precedence_file_then_override_then_call(settings_file):
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"threads": 1, "gzip_level": 1}))
    assert nit.settings.current().threads == 1
    with nit.settings.override(threads=2):
        assert nit.settings.current().threads == 2
        with nit.settings.override(gzip_level=9):
            inner = nit.settings.current()
            assert (inner.threads, inner.gzip_level) == (2, 9)
        resolved = nit.settings.resolve(None, {"threads": 3})
        assert (resolved.threads, resolved.gzip_level) == (3, 1)
    assert nit.settings.current().threads == 1


def test_explicit_settings_object_ignores_file(settings_file):
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"threads": 7}))
    resolved = nit.settings.resolve(nit.Settings(), {"strict": False})
    assert resolved.threads == 0 and resolved.strict is False


def test_unknown_key_in_file_warns(settings_file):
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(json.dumps({"$schema": "x", "sidcar": False, "threads": 2}))
    with pytest.warns(UserWarning, match="unknown setting 'sidcar'"):
        s = nit.config.load()
    assert s.threads == 2 and s.sidecar is True


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{", "not valid JSON"),
        ("[]", "JSON object"),
        ('{"orientation": "LPS"}', "`orientation`"),
        ('{"gzip_level": 0}', "`gzip_level`"),
        ('{"output_naming": "{nope}"}', "`output_naming`"),
    ],
)
def test_bad_file_is_a_config_error_naming_the_file(settings_file, content, match):
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(content)
    with pytest.raises(nit.ConfigError, match=match) as info:
        nit.config.load()
    assert str(settings_file) in str(info.value)


def test_init_save_round_trip(settings_file):
    assert nit.config.init() == settings_file
    assert json.loads(settings_file.read_text()) == nit.Settings().to_dict()
    with pytest.raises(FileExistsError):
        nit.config.init()
    nit.config.save(nit.Settings(orientation="native", sidecar_exclude=["PatientName"]))
    s = nit.config.load()
    assert s.orientation == "native" and s.sidecar_exclude == ["PatientName"]
    nit.config.init(force=True)
    assert nit.config.load() == nit.Settings()


def test_settings_are_immutable_values():
    s = nit.Settings()
    changed = s.replace(strict=False)
    assert s.strict is True and changed.strict is False
    assert changed != s and changed == nit.Settings(strict=False)
    with pytest.raises(AttributeError, match="immutable"):
        s.strict = False
    with pytest.raises(AttributeError):
        s.no_such_setting
    assert pickle.loads(pickle.dumps(changed)) == changed


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"reorient": True}, "unknown setting `reorient`"),
        ({"orientation": "LPS"}, "`orientation`"),
        ({"threads": -1}, "`threads`"),
        ({"gzip_level": 10}, "`gzip_level`"),
        ({"sidecar_exclude": "PatientName"}, "`sidecar_exclude`"),
        ({"output_naming": "a/b"}, "`output_naming`"),
    ],
)
def test_invalid_settings_name_the_problem(bad, match):
    with pytest.raises(nit.ConfigError, match=match):
        nit.Settings(**bad)
    with pytest.raises(ValueError):
        nit.Settings(**bad)


def test_non_json_value_is_a_type_error():
    with pytest.raises(TypeError):
        nit.Settings(threads=object())


def test_xdg_config_home(monkeypatch, tmp_path):
    monkeypatch.delenv("NIITROUS_CONFIG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert nit.config.path() == tmp_path / "xdg" / "niitrous" / "settings.json"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert nit.config.path() == tmp_path / "home" / ".config" / "niitrous" / "settings.json"
