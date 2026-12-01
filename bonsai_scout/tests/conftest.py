import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import Page
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DATA_FOLDER = REPO_ROOT / "examples" / "example_data" / "simulated_binary_6_gens_samplingNoise"

# An annotation whose column name holds a path separator. Preprocessing used to
# crash on it; it has to end up in the app under the sanitised name
# "annot_lab_site" (see test_annotation_name_with_slash.py).
SLASH_ANNOTATION_COLUMN = "lab/site"
SLASH_ANNOTATION_LABS = ["Basel", "Vienna", "Zurich"]


def _write_annotation_folder(annotation_folder):
    """Copy the example's annotation folder and add the "lab/site" annotation."""
    shutil.copytree(EXAMPLE_DATA_FOLDER / "annotation", annotation_folder)
    cell_ids = (EXAMPLE_DATA_FOLDER / "cellID.txt").read_text().split()
    lines = ["," + SLASH_ANNOTATION_COLUMN]
    for cell_id in cell_ids:
        # Cell-IDs spell out the binary lineage ("Cell010111"); picking the lab
        # by the first two generations gives labs that follow the tree.
        lab = SLASH_ANNOTATION_LABS[int(cell_id[4:6], 2) % len(SLASH_ANNOTATION_LABS)]
        lines.append("{},{}".format(cell_id, lab))
    (annotation_folder / "lab_site_annotation.csv").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="session")
def slash_annotation_labs():
    """Categories of the "lab/site" annotation that `example_results_folder` adds."""
    return list(SLASH_ANNOTATION_LABS)


@pytest.fixture(scope="session")
def example_results_folder(tmp_path_factory):
    """Build the tiny 64-cell example dataset fresh (same commands as the
    README's "Example 1", plus one extra annotation file, see
    `_write_annotation_folder`) and point BONSAI_DATA_PATH/BONSAI_SETTINGS_PATH
    at it, mirroring the env-var contract run_bonsai_scout_app.py sets up
    before launching the app.

    Must be requested before `app` wherever both are requested: pytest
    resolves same-scope sibling fixtures in parameter-list order, and the
    `app` subprocess needs these env vars set before it starts. Browser tests
    should request `app_page`, which takes care of that order.
    """
    base = tmp_path_factory.mktemp("bonsai_scout_e2e")
    results_folder = base / "results"
    config_path = base / "example_configs.yaml"
    annotation_folder = base / "annotation"
    _write_annotation_folder(annotation_folder)

    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "bonsai" / "create_config_file.py"),
            "--new_yaml_path", str(config_path),
            "--dataset", "simulated_binary_6_gens_samplingNoise",
            "--data_folder", str(EXAMPLE_DATA_FOLDER),
            "--results_folder", str(results_folder),
            "--input_is_sanity_output", "True",
            "--zscore_cutoff", "1.0",
            "--nnn_n_randommoves", "10",
            "--nnn_n_randomtrees", "2",
            "--use_knn", "10",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "bonsai" / "bonsai_main.py"),
            "--config_filepath", str(config_path),
            "--step", "all",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "bonsai_scout" / "bonsai_scout_preprocess.py"),
            "--results_folder", str(results_folder),
            "--annotation_path", str(annotation_folder),
            "--take_all_genes", "False",
            "--config_filepath", "",
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    os.environ["BONSAI_DATA_PATH"] = str(results_folder / "bonsai_vis_data.hdf")
    os.environ["BONSAI_SETTINGS_PATH"] = str(results_folder / "bonsai_vis_settings.json")
    return results_folder


# An absolute Path (rather than a string) skips shiny.pytest's `request.path`-relative
# resolution, which only works at module/class/function scope, not session scope.
# The variable name `app` must match the `app` parameter name test functions use.
app = create_app_fixture(REPO_ROOT / "bonsai_scout" / "app.py", scope="session")


# True once Bonsai-scout has finished starting a session: the first tree is
# drawn, the "loading" modal is gone and the server is idle.
_APP_READY_JS = """() => {
    const tree = document.querySelector('#make_tree img');
    return Boolean(tree && tree.src && tree.src.startsWith('data:image'))
        && !document.querySelector('#shiny-modal')
        && !document.documentElement.classList.contains('shiny-busy');
}"""


def wait_for_app_ready(page: Page, timeout: float = 60000) -> None:
    """Wait until Bonsai-scout has finished starting the session on `page`.

    While a session starts, the app shows a modal and draws the first tree;
    only then does it apply its initial settings, including opening the
    "Annotation" accordion panel. Interacting before that races the server:
    a panel a test opens gets closed again. The first session on a freshly
    started app is slow enough to lose that race, so whichever test runs
    first used to fail. The check has to hold twice in a row, because the
    server briefly goes idle between drawing the tree and its last updates.
    """
    page.wait_for_function(_APP_READY_JS, timeout=timeout)
    page.wait_for_timeout(250)
    page.wait_for_function(_APP_READY_JS, timeout=timeout)


@pytest.fixture
def app_page(example_results_folder, app: ShinyAppProc, page: Page) -> Page:
    """A browser page with Bonsai-scout opened and fully started.

    Depends on `example_results_folder` before `app`, so the env vars the
    `app` subprocess reads are set before it starts.
    """
    page.goto(app.url)
    wait_for_app_ready(page)
    return page
