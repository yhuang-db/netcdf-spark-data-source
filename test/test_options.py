import os

import pytest

from netcdf_spark.options import parse_options, resolve_paths


def test_defaults(small_file):
    opts = parse_options({"path": small_file})
    assert opts.paths == (os.path.abspath(small_file),)
    assert opts.variables is None
    assert opts.chunk_size is None
    assert opts.decode_times is True
    assert opts.mask_and_scale is True
    assert opts.include_file_path is False
    assert opts.file_path_column == "_file"
    assert opts.batch_size == 65536


def test_keys_are_case_insensitive(small_file):
    opts = parse_options(
        {
            "PATH": small_file,
            "Variables": "air, humidity",
            "chunkSize": "2",
            "DECODETIMES": "false",
            "maskAndScale": "0",
            "includeFilePath": "yes",
            "filePathColumn": "source",
            "batchSize": "10",
        }
    )
    assert opts.variables == ("air", "humidity")
    assert opts.chunk_size == 2
    assert opts.decode_times is False
    assert opts.mask_and_scale is False
    assert opts.include_file_path is True
    assert opts.file_path_column == "source"
    assert opts.batch_size == 10


def test_empty_variables_means_default(small_file):
    assert parse_options({"path": small_file, "variables": " , "}).variables is None


@pytest.mark.parametrize("key, value", [("chunkSize", "0"), ("chunkSize", "abc"), ("batchSize", "-1")])
def test_invalid_numbers(small_file, key, value):
    with pytest.raises(ValueError, match=key):
        parse_options({"path": small_file, key: value})


def test_invalid_boolean(small_file):
    with pytest.raises(ValueError, match="decodeTimes"):
        parse_options({"path": small_file, "decodeTimes": "maybe"})


def test_missing_path():
    with pytest.raises(ValueError, match="needs a path"):
        parse_options({})


def test_resolve_directory(multi_dir):
    paths = resolve_paths(multi_dir)
    assert [os.path.basename(p) for p in paths] == ["air_part_1.nc", "air_part_2.nc"]


def test_resolve_glob_and_comma_list(small_file, multi_dir):
    pattern = os.path.join(multi_dir, "*_2.nc")
    paths = resolve_paths(f"{small_file}, {pattern}")
    assert [os.path.basename(p) for p in paths] == ["air_temperature_small.nc", "air_part_2.nc"]


def test_resolve_deduplicates_and_sorts(multi_dir):
    first = os.path.join(multi_dir, "air_part_1.nc")
    paths = resolve_paths(f"{multi_dir},{first}")
    assert len(paths) == 2
    assert list(paths) == sorted(paths)


def test_resolve_file_scheme(small_file):
    assert resolve_paths("file://" + os.path.abspath(small_file)) == (os.path.abspath(small_file),)
    assert resolve_paths("file:" + os.path.abspath(small_file)) == (os.path.abspath(small_file),)


def test_resolve_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_paths(str(tmp_path / "nope.nc"))


def test_resolve_empty_directory(tmp_path):
    (tmp_path / "notes.txt").write_text("not netcdf")
    with pytest.raises(FileNotFoundError, match="No NetCDF files"):
        resolve_paths(str(tmp_path))
