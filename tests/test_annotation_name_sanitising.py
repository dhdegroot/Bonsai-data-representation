"""
Tests for making the column names of annotation-files safe to use as annotation-IDs.

The column names of the annotation-files end up, prefixed by 'annot_', 'annot_num_' or 'annot_categorized_', in file
names (the stats of the annotation-guided clustering) and in the keys of the HDF-file that Bonsai-scout reads. A
column name like 'lab/site' therefore used to crash the preprocessing of Bonsai-scout: the slash was read as a path
separator, pointing into a folder that did not exist.
"""
import os

import pandas as pd
import pytest

from bonsai.bonsai_dataprocessing import SCData
from bonsai.bonsai_helpers import sanitise_annotation_name
from downstream_analyses.clustering_to_maximize_NMI import annotbased_clustering_wrapper, mindist_clustering_wrapper

CELL_IDS = ['Cell{}'.format(ind) for ind in range(6)]


def make_scdata(cell_ids):
    """
    Builds an SCData-object without data, that only knows the cell-IDs and the cellstate-IDs.
    :param cell_ids: List of cell-IDs.
    :return: The SCData-object.
    """
    sc_data = SCData(onlyObject=True)
    sc_data.metadata.cellIds = list(cell_ids)
    sc_data.metadata.nCells = len(cell_ids)
    # Fewer cellstates than cells, such that the annotation-file cannot be mistaken for a cellstate-annotation
    sc_data.metadata.csIds = ['cs_0', 'cs_1']
    sc_data.metadata.nCss = 2
    return sc_data


def write_annotation_file(folder, columns, filename='annotation.csv'):
    """
    Writes an annotation-file with one row per cell in CELL_IDS.
    :param folder: Folder to write to, as a pathlib.Path.
    :param columns: Dictionary from column name to the list of values, one per cell.
    :param filename: The extension decides on the delimiter, '.csv' or '.tsv'.
    :return: The folder, as a string.
    """
    sep = '\t' if filename.endswith('.tsv') else ','
    pd.DataFrame(columns, index=CELL_IDS).to_csv(folder / filename, sep=sep)
    return str(folder)


@pytest.mark.parametrize('name, expected', [
    ('lab/site', 'lab_site'),
    ('lab\\site', 'lab_site'),
    ('cell type', 'cell_type'),
    ('cell-type', 'cell_type'),
    ('cell.type', 'cell_type'),
    ('a/b\\c d-e.f', 'a_b_c_d_e_f'),
    ('/leading/and/trailing/', '_leading_and_trailing_'),
    ('Second_Cousins', 'Second_Cousins'),
])
def test_sanitise_annotation_name_replaces_unsafe_characters(name, expected):
    assert sanitise_annotation_name(name) == expected


@pytest.mark.parametrize('name', ['lab/site', 'lab\\site', '../../outside', 'a/b\\c'])
def test_sanitised_annotation_name_is_a_single_path_component(name):
    """Used in a file name, the sanitised name may not point into another folder."""
    sanitised = sanitise_annotation_name(name)
    assert '/' not in sanitised
    assert '\\' not in sanitised
    assert os.path.basename(sanitised) == sanitised


def test_sanitise_annotation_name_accepts_non_string_names():
    """Pandas gives non-string column names when the header of the annotation-file is missing."""
    assert sanitise_annotation_name(3) == '3'


def test_categorical_annotation_with_slash_gets_safe_name(tmp_path):
    labs = ['Basel', 'Vienna', 'Zurich', 'Basel', 'Vienna', 'Zurich']
    annotation_folder = write_annotation_file(tmp_path, {'lab/site': labs, 'batch\\run': list('aabbcc')})

    cell_df, _, _ = make_scdata(CELL_IDS).get_annotations_with_cs(annotation_folder)

    assert list(cell_df.columns) == ['annot_lab_site', 'annot_batch_run']
    assert list(cell_df.index) == CELL_IDS
    assert list(cell_df['annot_lab_site']) == labs


def test_numerical_annotation_with_slash_gets_safe_names(tmp_path):
    """A numerical column with few distinct values is stored twice: as numbers, and as categories."""
    annotation_folder = write_annotation_file(tmp_path, {'plate/number': [1, 2, 3, 1, 2, 3]})

    cell_df, _, _ = make_scdata(CELL_IDS).get_annotations_with_cs(annotation_folder)

    assert list(cell_df.columns) == ['annot_num_plate_number', 'annot_categorized_plate_number']
    assert list(cell_df['annot_num_plate_number']) == [1., 2., 3., 1., 2., 3.]
    assert list(cell_df['annot_categorized_plate_number']) == ['c_1.0', 'c_2.0', 'c_3.0', 'c_1.0', 'c_2.0', 'c_3.0']


@pytest.mark.parametrize('column_name', ['num/kind', 'num kind', 'num-kind', 'num.kind', 'num_kind'])
def test_categorical_annotation_cannot_get_numerical_prefix(tmp_path, column_name):
    """
    Bonsai-scout reads every 'annot_num_'-column as numbers, so a categorical column may never get that prefix,
    also not when its name only starts with 'num_' after the unsafe characters were replaced.
    """
    annotation_folder = write_annotation_file(tmp_path, {column_name: list('xyxyxy')})

    cell_df, _, _ = make_scdata(CELL_IDS).get_annotations_with_cs(annotation_folder)

    assert list(cell_df.columns) == ['annot_usernum_kind']


def test_tsv_annotation_with_slash_gets_safe_name(tmp_path):
    annotation_folder = write_annotation_file(tmp_path, {'lab/site': list('aabbcc')}, filename='annotation.tsv')

    cell_df, _, _ = make_scdata(CELL_IDS).get_annotations_with_cs(annotation_folder)

    assert list(cell_df.columns) == ['annot_lab_site']


def test_all_annotation_names_can_be_used_as_file_names(tmp_path):
    """Mirrors how the preprocessing of Bonsai-scout builds the path to the stats of the annotation-guided clustering."""
    annotation_folder = write_annotation_file(tmp_path, {'lab/site': list('aabbcc'),
                                                         'batch\\run': list('ababab'),
                                                         'plate/number': [1, 2, 3, 1, 2, 3],
                                                         'num/kind': list('xyxyxy')})
    tracking_folder = tmp_path / 'annot_based_clustering_stats'
    tracking_folder.mkdir()

    cell_df, _, _ = make_scdata(CELL_IDS).get_annotations_with_cs(annotation_folder)

    for annot_id in cell_df.columns:
        tracking_path = os.path.join(str(tracking_folder), annot_id + '_clustering_stats_random.tsv')
        pd.DataFrame({'n_clusters': [1]}).to_csv(tracking_path, index=False, sep='\t')
    assert len(os.listdir(tracking_folder)) == len(cell_df.columns) == 5


def test_clustering_wrappers_store_stats_for_annotation_id_with_slash(tmp_path):
    """The wrappers get the column name as the user gave it, and use it in the file name of the stats."""
    nwk_str = "((c1:0.1,c2:0.1)i1:1.0,(c3:0.1,c4:0.1)i2:1.0)root;"
    annotation_dict = {'c1': 'A', 'c2': 'A', 'c3': 'B', 'c4': 'B'}
    cell_ids = list(annotation_dict.keys())

    _, _, tracking_path_annotbased = annotbased_clustering_wrapper(nwk_str, annotation_dict, cell_ids,
                                                                   tracking_folder=str(tmp_path),
                                                                   annotation_id='lab/site', verbose=False)
    _, _, tracking_path_mindist = mindist_clustering_wrapper(nwk_str, annotation_dict, cell_ids,
                                                             tracking_folder=str(tmp_path),
                                                             annotation_id='lab/site', verbose=False)

    assert sorted(os.listdir(tmp_path)) == ['lab_site_annotbased_clustering_stats.tsv',
                                            'lab_site_mindist_clustering_stats.tsv']
    assert os.path.dirname(tracking_path_annotbased) == str(tmp_path)
    assert os.path.dirname(tracking_path_mindist) == str(tmp_path)
