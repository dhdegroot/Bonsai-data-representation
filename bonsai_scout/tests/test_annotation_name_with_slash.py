"""
Regression test for annotation files whose column names hold a path separator.

A column named "lab/site" used to crash `bonsai_scout_preprocess.py`: the
annotation name "annot_lab/site" was used in the file name of the
annotation-guided clustering stats, pointing into a folder that did not
exist. Column names are now sanitised, so the annotation has to reach the
app as "annot_lab_site". The `example_results_folder` fixture adds such a
column to the example's annotation.
"""

from playwright.sync_api import Page, expect
from shiny.playwright import controller
from shiny.run import ShinyAppProc

# The app labels an annotation by its name without the "annot_" prefix, capitalised.
ANNOTATION_LABEL = "Lab_site"


def test_preprocessing_stores_slash_annotation_under_sanitised_name(example_results_folder):
    stats_folder = example_results_folder / "annot_based_clustering_stats"

    # The fixture already ran preprocessing; reaching this point means it did
    # not crash. The clustering stats sit directly in the stats folder, not in
    # an "annot_lab" subfolder.
    assert (stats_folder / "annot_lab_site_clustering_stats_random.tsv").is_file()
    assert [path.name for path in stats_folder.iterdir() if path.is_dir()] == []


def test_slash_annotation_can_be_selected_as_node_color(
    example_results_folder, app: ShinyAppProc, page: Page, slash_annotation_labs
):
    page.goto(app.url)

    node_color = controller.InputSelectize(page, "node_style")
    legend = controller.OutputUi(page, "legend_content")

    # The server fills the choices once the session has started; the
    # annotation has to be among them before it can be picked.
    page.wait_for_function(
        """([selector, label]) => {
            const select = document.querySelector(selector);
            return Boolean(select && select.selectize && label in select.selectize.options);
        }""",
        arg=["#node_style", ANNOTATION_LABEL],
        timeout=15000,
    )

    node_color.set(ANNOTATION_LABEL)
    node_color.expect_selected([ANNOTATION_LABEL])

    # The legend lists the categories of the selected annotation.
    for lab in slash_annotation_labs:
        expect(legend.loc).to_contain_text(lab, timeout=15000)
    assert page.locator(".shiny-notification, .shiny-output-error").count() == 0
