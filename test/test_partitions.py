import pickle

from netcdf_spark.partitions import NetCDFPartition, split_ranges


def test_no_chunking_is_one_partition():
    parts = split_ranges("f.nc", [(0, 10), (0, 3)], None)
    assert parts == [NetCDFPartition("f.nc", ((0, 10), (0, 3)))]
    assert parts[0].num_rows == 30


def test_chunks_along_first_dimension():
    parts = split_ranges("f.nc", [(2, 9), (0, 3)], 3)
    assert [p.ranges for p in parts] == [
        ((2, 5), (0, 3)),
        ((5, 8), (0, 3)),
        ((8, 9), (0, 3)),
    ]
    assert sum(p.num_rows for p in parts) == 7 * 3


def test_chunk_larger_than_dimension():
    parts = split_ranges("f.nc", [(0, 4)], 100)
    assert [p.ranges for p in parts] == [((0, 4),)]


def test_empty_selection_has_no_partitions():
    assert split_ranges("f.nc", [(0, 4), (2, 2)], None) == []
    assert split_ranges("f.nc", [(3, 1)], 2) == []


def test_partition_is_picklable():
    part = NetCDFPartition("f.nc", ((0, 1), (2, 3)))
    assert pickle.loads(pickle.dumps(part)) == part


def test_empty_partition_has_zero_rows():
    assert NetCDFPartition("f.nc", ((0, 0), (0, 3))).num_rows == 0
