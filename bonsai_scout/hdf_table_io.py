"""Store pandas DataFrames in an HDF5-file using only h5py.

Bonsai-scout used to store its tables with `DataFrame.to_hdf` and read them with `pandas.read_hdf`. Both go through
PyTables, which stores part of the table-layout as pickled HDF5-attributes and unpickles those again on reading. That
means that opening a maliciously crafted `bonsai_vis_data.hdf` could execute arbitrary code (GHSA-3r7g-mq96-7hhc).

The functions here store the same tables as plain HDF5-datasets, so that nothing is ever pickled or unpickled.

Layout of a table stored at `key`:

    <key>                       group, with attributes
                                    bonsai_table_format   version of this layout
                                    columns               JSON-list with the column-names, in order
                                    index_name            JSON-encoded name of the index
    <key>/index                 the row-labels
    <key>/col_<i>               values of the i-th column. For a categorical column these are the integer codes
                                (-1 for a missing value) and the attribute `ordered` is set
    <key>/col_<i>_categories    categories of the i-th column, only for a categorical column

Strings are stored as variable-length utf-8. Since HDF5 has no missing value for strings, a string-dataset `<name>`
with missing values gets a boolean companion-dataset `<name>_isna`.
"""
import json

import h5py
import numpy as np
import pandas as pd

TABLE_FORMAT_ATTR = 'bonsai_table_format'
TABLE_FORMAT_VERSION = 1


class OutdatedBonsaiDataError(Exception):
    """The file was created by a version of bonsai_scout_preprocess.py that is no longer supported."""


def _to_json_name(name):
    return name.item() if isinstance(name, np.generic) else name


def _write_values(group, name, values, description):
    """Store a 1D-array of booleans, integers, floats or strings as the dataset `name` in `group`."""
    values = np.asarray(values)
    if values.dtype.kind in 'biuf':
        group.create_dataset(name, data=values)
        return
    if values.dtype.kind not in 'OUT':
        raise TypeError("Cannot store {} with dtype {} in the HDF5-file.".format(description, values.dtype))

    values = values.astype(object)
    isna = np.asarray(pd.isna(values), dtype=bool)
    if not all(isinstance(value, str) for value in values[~isna]):
        raise TypeError("Cannot store {} in the HDF5-file, because it contains a mix of text and other "
                        "types of values.".format(description))
    values[isna] = ''
    group.create_dataset(name, data=values, dtype=h5py.string_dtype())
    if isna.any():
        group.create_dataset(name + '_isna', data=isna)


def _read_values(group, name):
    dataset = group[name]
    if h5py.check_string_dtype(dataset.dtype) is None:
        return dataset[:]
    values = dataset.asstr()[:].astype(object)
    if (name + '_isna') in group:
        values[group[name + '_isna'][:]] = np.nan
    # A list makes pandas pick its default dtype for strings
    return values.tolist()


def write_dataframe(h5file, key, df):
    """
    Store the dataframe `df` at `key` in the opened h5py-file (or -group) `h5file`. Columns can contain booleans,
    integers, floats, strings or categoricals. Anything that is already stored at `key` is replaced.
    """
    if isinstance(df.index, pd.MultiIndex) or isinstance(df.columns, pd.MultiIndex):
        raise TypeError("Cannot store a dataframe with a MultiIndex at '{}'.".format(key))
    if key in h5file:
        del h5file[key]
    group = h5file.create_group(key)
    group.attrs[TABLE_FORMAT_ATTR] = TABLE_FORMAT_VERSION
    group.attrs['columns'] = json.dumps([_to_json_name(col) for col in df.columns])
    group.attrs['index_name'] = json.dumps(_to_json_name(df.index.name))
    _write_values(group, 'index', df.index, "the index of table '{}'".format(key))

    for col_ind in range(df.shape[1]):
        column = df.iloc[:, col_ind]
        name = 'col_{}'.format(col_ind)
        description = "column '{}' of table '{}'".format(df.columns[col_ind], key)
        if isinstance(column.dtype, pd.CategoricalDtype):
            group.create_dataset(name, data=np.asarray(column.cat.codes))
            group[name].attrs['ordered'] = bool(column.cat.ordered)
            _write_values(group, name + '_categories', column.cat.categories, "the categories of " + description)
        else:
            _write_values(group, name, column, description)


def check_table_format(h5file, key):
    """Raise an OutdatedBonsaiDataError if the table at `key` was not stored by `write_dataframe`."""
    group = h5file[key]
    version = group.attrs.get(TABLE_FORMAT_ATTR)
    if version is None:
        raise OutdatedBonsaiDataError(
            "The table '{}' in '{}' was stored by an older version of Bonsai, in a format that Bonsai-scout no "
            "longer reads for security reasons.\nPlease re-run bonsai_scout/bonsai_scout_preprocess.py on this "
            "results-folder to regenerate the file.".format(key, h5file.file.filename))
    if version > TABLE_FORMAT_VERSION:
        raise OutdatedBonsaiDataError(
            "The table '{}' in '{}' was stored by a newer version of Bonsai than the one you are running.\n"
            "Please update Bonsai.".format(key, h5file.file.filename))
    return group


def read_dataframe(h5file, key):
    """
    Read the dataframe that `write_dataframe` stored at `key` in the opened h5py-file (or -group) `h5file`.
    Raises a KeyError if there is nothing at `key`, and an OutdatedBonsaiDataError if the table at `key` was stored
    by an older version of Bonsai.
    """
    group = check_table_format(h5file, key)
    columns = json.loads(group.attrs['columns'])
    index = pd.Index(_read_values(group, 'index'), name=json.loads(group.attrs['index_name']))

    data = {}
    for col_ind in range(len(columns)):
        name = 'col_{}'.format(col_ind)
        if (name + '_categories') in group:
            data[col_ind] = pd.Categorical.from_codes(group[name][:],
                                                      categories=pd.Index(_read_values(group, name + '_categories')),
                                                      ordered=bool(group[name].attrs['ordered']))
        else:
            data[col_ind] = _read_values(group, name)
    df = pd.DataFrame(data, index=index)
    df.columns = columns
    return df
