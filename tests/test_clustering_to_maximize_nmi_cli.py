"""
Tests for reading the annotation in the stand-alone script downstream_analyses/clustering_to_maximize_NMI.py.

The script reads the column of the annotation-file that is named by --annotation_id. It used to do that through
DataFrame.itertuples(), which renames columns whose names are not valid Python identifiers (like 'lab/site' or
'cell type'), so that the script failed with an AttributeError on such names.
"""
import os
import subprocess
import sys

import pytest

from downstream_analyses.clustering_to_maximize_NMI import read_annotation_dict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NWK_STR = "((c1:0.1,c2:0.1)i1:1.0,(c3:0.1,c4:0.1)i2:1.0)root;"
CELL_IDS = ['c1', 'c2', 'c3', 'c4']
ANNOTATION_CSV = (",lab/site,cell type,cluster\n"
                  "c1,A,x,1\n"
                  "c2,A,x,1\n"
                  "c3,B,y,2\n"
                  "c4,B,y,2\n")


@pytest.fixture
def annotation_csv(tmp_path):
    path = tmp_path / 'annotation.csv'
    path.write_text(ANNOTATION_CSV)
    return str(path)


@pytest.mark.parametrize('annotation_id, expected', [
    ('lab/site', {'c1': 'A', 'c2': 'A', 'c3': 'B', 'c4': 'B'}),
    ('cell type', {'c1': 'x', 'c2': 'x', 'c3': 'y', 'c4': 'y'}),
    ('cluster', {'c1': 1, 'c2': 1, 'c3': 2, 'c4': 2}),
])
def test_read_annotation_dict_reads_column_by_its_name(annotation_csv, annotation_id, expected):
    assert read_annotation_dict(annotation_csv, annotation_id) == expected


def test_read_annotation_dict_reads_tsv(tmp_path):
    path = tmp_path / 'annotation.tsv'
    path.write_text(ANNOTATION_CSV.replace(',', '\t'))
    assert read_annotation_dict(str(path), 'lab/site') == {'c1': 'A', 'c2': 'A', 'c3': 'B', 'c4': 'B'}


def test_read_annotation_dict_names_the_available_annotations_for_a_missing_column(annotation_csv):
    with pytest.raises(ValueError, match=r"'lab_site' is not in the header.*lab/site, cell type, cluster"):
        read_annotation_dict(annotation_csv, 'lab_site')


def test_read_annotation_dict_refuses_other_file_types(tmp_path):
    path = tmp_path / 'annotation.txt'
    path.write_text(ANNOTATION_CSV)
    with pytest.raises(ValueError, match='neither .tsv nor .csv'):
        read_annotation_dict(str(path), 'lab/site')


def run_script(tmp_path, annotation_csv, annotation_id):
    nwk_file = tmp_path / 'tree.nwk'
    nwk_file.write_text(NWK_STR + '\n')
    cell_names_file = tmp_path / 'cell_ids.txt'
    cell_names_file.write_text('\n'.join(CELL_IDS) + '\n')
    return subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, 'downstream_analyses', 'clustering_to_maximize_NMI.py'),
         '--nwk_file', str(nwk_file),
         '--annotation_file', annotation_csv,
         '--annotation_id', annotation_id,
         '--cell_names_file', str(cell_names_file),
         '--results_folder', str(tmp_path / 'results'),
         '--verbose', 'False'],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)


def test_script_clusters_on_annotation_whose_name_is_not_an_identifier(tmp_path, annotation_csv):
    result = run_script(tmp_path, annotation_csv, 'lab/site')

    assert result.returncode == 0, result.stderr
    nmi_scores = (tmp_path / 'results' / 'normalized_mutual_information_scores.tsv').read_text()
    assert 'annot_based_clst_of_lab/site' in nmi_scores
    assert (tmp_path / 'results' / 'clustering_results.tsv').is_file()


def test_script_exits_with_message_for_missing_annotation(tmp_path, annotation_csv):
    result = run_script(tmp_path, annotation_csv, 'lab_site')

    assert result.returncode != 0
    assert "'lab_site' is not in the header" in result.stderr
    assert 'AttributeError' not in result.stderr
