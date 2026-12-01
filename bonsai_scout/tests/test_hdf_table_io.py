"""
Tests for `bonsai_scout/hdf_table_io.py`, which stores the tables of `bonsai_vis_data.hdf` as plain HDF5-datasets.

These replaced `DataFrame.to_hdf`/`pandas.read_hdf`, since reading those files goes through PyTables, which unpickles
HDF5-attributes and can therefore execute code from a malicious file (GHSA-3r7g-mq96-7hhc).
"""
import pickle

import h5py
import numpy as np
import pandas as pd
import pytest

from bonsai_scout.hdf_table_io import OutdatedBonsaiDataError, check_table_format, read_dataframe, write_dataframe


def _roundtrip(tmp_path, df, key='group/table'):
    path = tmp_path / 'tables.hdf'
    with h5py.File(path, 'w') as h5file:
        write_dataframe(h5file, key, df)
    with h5py.File(path, 'r') as h5file:
        return read_dataframe(h5file, key)


def _example_df():
    """All column-types that bonsai_scout_preprocess.py writes, with and without missing values."""
    cell_ids = ['cell_{}'.format(ind) for ind in range(5)]
    return pd.DataFrame({
        'annot_celltype': pd.Categorical(['B', 'T', 'NaN', 'B', 'T']),
        'annot_missing_cat': pd.Categorical(['B', None, 'T', 'B', None]),
        'annot_ordered': pd.Categorical(['lo', 'hi', 'lo', 'mid', 'hi'], categories=['lo', 'mid', 'hi'], ordered=True),
        'annot_bool_cat': pd.Categorical([True, False, True, True, False]),
        'annot_num_measurement': [0.7, np.nan, 0.29, 0.493, -1e-12],
        'annot_categorized_measurement': ['c_0.7', 'c_nan', 'c_0.29', 'c_0.493', 'c_-1e-12'],
        'annot_missing_str': ['a', np.nan, 'c', None, 'ünïcödé'],
        'cell_ind_to_vert_ind': np.arange(5, dtype=np.int64),
        'is_leaf': [True, False, True, True, False],
    }, index=cell_ids)


def test_roundtrip_preserves_values_dtypes_and_order(tmp_path):
    df = _example_df()
    pd.testing.assert_frame_equal(_roundtrip(tmp_path, df), df)


def test_roundtrip_gives_same_dict_as_bonsai_scout_reads(tmp_path):
    """Bonvis_metadata only uses `.to_dict(orient='list')` of the tables."""
    df = _example_df()
    expected = df.to_dict(orient='list')
    result = _roundtrip(tmp_path, df).to_dict(orient='list')
    assert list(result.keys()) == list(expected.keys())
    for col in expected:
        assert [type(value) for value in result[col]] == [type(value) for value in expected[col]]
        pd.testing.assert_series_equal(pd.Series(result[col]), pd.Series(expected[col]))


def test_roundtrip_edge_dataframe_with_default_index(tmp_path):
    df = pd.DataFrame({'source': ['root', 'root', 'n1'], 'source_ind': [0, 0, 1], 'target': ['n1', 'n2', 'n3'],
                       'target_ind': [1, 2, 3], 'dist': [0.1, 0.25, 0.0]})
    pd.testing.assert_frame_equal(_roundtrip(tmp_path, df), df)


def test_roundtrip_empty_and_all_missing_columns(tmp_path):
    df = pd.DataFrame({'annot_a': pd.Categorical([None, None]), 'annot_num_b': [np.nan, np.nan]}, index=['c0', 'c1'])
    pd.testing.assert_frame_equal(_roundtrip(tmp_path, df), df)

    # Without any values, the dtype of text-columns (and of the index) cannot be recovered
    no_rows = _example_df().iloc[:0]
    pd.testing.assert_frame_equal(_roundtrip(tmp_path, no_rows), no_rows, check_dtype=False, check_index_type=False)


def test_column_names_are_not_used_as_hdf5_paths(tmp_path):
    """A '/' in a dataset-name would create a nested group, and duplicate names would overwrite each other."""
    df = pd.DataFrame([[1, 'x', 2.0, 3]], columns=['annot_a/b', 'annot_..', 'annot_dup', 'annot_dup'], index=['c0'])
    pd.testing.assert_frame_equal(_roundtrip(tmp_path, df), df)


def test_index_name_is_preserved(tmp_path):
    df = pd.DataFrame({'annot_a': [1, 2]}, index=pd.Index(['c0', 'c1'], name='cellID'))
    pd.testing.assert_frame_equal(_roundtrip(tmp_path, df), df)


def test_writing_replaces_existing_table(tmp_path):
    path = tmp_path / 'tables.hdf'
    new_df = pd.DataFrame({'annot_b': ['x']}, index=['c0'])
    with h5py.File(path, 'w') as h5file:
        write_dataframe(h5file, 'group/table', _example_df())
        write_dataframe(h5file, 'group/table', new_df)
        pd.testing.assert_frame_equal(read_dataframe(h5file, 'group/table'), new_df)


def test_nothing_is_pickled(tmp_path):
    """The file must be readable with h5py only, so no attribute or dataset may contain a pickle."""
    path = tmp_path / 'tables.hdf'
    with h5py.File(path, 'w') as h5file:
        write_dataframe(h5file, 'group/table', _example_df())

    def is_pickle(value):
        if not isinstance(value, (bytes, np.bytes_)):
            return False
        try:
            pickle.loads(value)
            return True
        except Exception:
            return False

    with h5py.File(path, 'r') as h5file:
        objects = [h5file]
        h5file.visititems(lambda name, obj: objects.append(obj))
        for obj in objects:
            for attr_name, attr_value in obj.attrs.items():
                assert not is_pickle(attr_value), '{}@{}'.format(obj.name, attr_name)
            if isinstance(obj, h5py.Dataset):
                assert obj.dtype.kind in 'biuf' or h5py.check_string_dtype(obj.dtype) is not None, obj.name


def test_mixed_type_column_is_refused(tmp_path):
    df = pd.DataFrame({'annot_mixed': pd.Series(['a', 1, 2.5], dtype=object)})
    with h5py.File(tmp_path / 'tables.hdf', 'w') as h5file:
        with pytest.raises(TypeError, match='annot_mixed'):
            write_dataframe(h5file, 'group/table', df)


def test_missing_table_raises_keyerror(tmp_path):
    with h5py.File(tmp_path / 'tables.hdf', 'w') as h5file:
        with pytest.raises(KeyError):
            read_dataframe(h5file, 'group/table')


def test_table_from_old_preprocessing_is_refused(tmp_path):
    """`DataFrame.to_hdf` stored tables as a group with (pickled) pandas-attributes, without our format-attribute."""
    path = tmp_path / 'old.hdf'
    with h5py.File(path, 'w') as h5file:
        group = h5file.create_group('cell_info/cell_info_dict')
        group.attrs['pandas_type'] = 'frame_table'
        group.attrs['non_index_axes'] = np.bytes_(pickle.dumps([(1, ['annot_default'])], protocol=0))
        group.create_dataset('table', data=np.zeros(3))

    with h5py.File(path, 'r') as h5file:
        with pytest.raises(OutdatedBonsaiDataError, match='re-run bonsai_scout/bonsai_scout_preprocess.py'):
            read_dataframe(h5file, 'cell_info/cell_info_dict')
        with pytest.raises(OutdatedBonsaiDataError):
            check_table_format(h5file, 'cell_info/cell_info_dict')


def test_table_from_newer_bonsai_is_refused(tmp_path):
    path = tmp_path / 'tables.hdf'
    with h5py.File(path, 'w') as h5file:
        write_dataframe(h5file, 'group/table', _example_df())
        h5file['group/table'].attrs['bonsai_table_format'] = 999
        with pytest.raises(OutdatedBonsaiDataError, match='update Bonsai'):
            read_dataframe(h5file, 'group/table')
