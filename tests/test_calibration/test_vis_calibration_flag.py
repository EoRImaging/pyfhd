from pathlib import Path

import importlib_resources
import numpy as np
import pytest

from pyfhd.calibration.calibration_utils import vis_calibration_flag
from pyfhd.io.pyfhd_io import convert_sav_to_dict, load, recarray_to_dict, save
from pyfhd.pyfhd_tools.test_utils import sav_file_vis_arr_swap_axes


@pytest.fixture
def data_dir():
    return importlib_resources.files("pyfhd.resources.test_data").joinpath(
        "calibration", "vis_calibration_flag"
    )


@pytest.fixture(
    scope="function", params=["point_zenith", "point_offzenith", "1088716296"]
)
def tag(request):
    return request.param


@pytest.fixture(scope="function", params=["run1", "run2", "run3"])
def run(request):
    return request.param


skip_tests = [["1088716296", "run3"], ["point_offzenith", "run3"]]


@pytest.fixture()
def before_file(tag, run, data_dir):
    if [tag, run] in skip_tests:
        return None
    before_file = Path(data_dir, f"{tag}_{run}_before_{data_dir.name}.h5")
    # If the h5 file already exists and has been created, return the path to it
    if before_file.exists():
        return before_file

    sav_file = before_file.with_suffix(".sav")
    sav_dict = convert_sav_to_dict(str(sav_file), "faked")

    print(type(sav_dict["obs"]))

    obs = recarray_to_dict(sav_dict["obs"])
    cal = recarray_to_dict(sav_dict["cal"])

    # Swap the freq and baseline dimensions
    gain = sav_file_vis_arr_swap_axes(cal["gain"])
    cal["gain"] = gain

    # Make a small pyfhd_config with just the variables needed for this func
    pyfhd_config = {}
    pyfhd_config["cal_amp_degree_fit"] = sav_dict["amp_degree"]
    pyfhd_config["cal_phase_degree_fit"] = sav_dict["phase_degree"]
    # This is set the opposite to FHD, which is no_calibration_frequency_flagging
    # Let's avoid double negatives, they're confusing
    pyfhd_config["flag_calibration_frequencies"] = False

    # super dictionary to save everything in
    h5_save_dict = {}
    h5_save_dict["obs"] = obs
    h5_save_dict["cal"] = cal
    h5_save_dict["pyfhd_config"] = pyfhd_config
    del h5_save_dict["cal"]["mode_params"]

    save(before_file, h5_save_dict, "before_file")

    return before_file


@pytest.fixture()
def after_file(tag, run, data_dir):
    if [tag, run] in skip_tests:
        return None
    after_file = Path(data_dir, f"{tag}_{run}_after_{data_dir.name}.h5")
    # If the h5 file already exists and has been created, return the path to it
    if after_file.exists():
        return after_file

    sav_file = after_file.with_suffix(".sav")
    sav_dict = convert_sav_to_dict(str(sav_file), "faked")

    obs = recarray_to_dict(sav_dict["obs"])

    save(after_file, obs, "after_file")

    return after_file


@pytest.mark.github_actions
def test_vis_calibration_flag(before_file, after_file):
    # TODO: this test would be best done with carefully crafted arrays to
    # validate the expected behavior based on math.

    """Runs the test on `vis_calibration_flag`. It reads in the data in before_file
    and after_file, and then calls `vis_calibration_flag`, checking the outputs
    match expectations"""
    if before_file is None or after_file is None:
        pytest.skip(
            "This test has been skipped either because we don't have the "
            "required FHD output or (for point_offzenith_run3) because of the "
            "difference of NumPy median and median in IDL. IDL doesn't take the "
            "average of the two middle numbers when dealing with an an array with "
            "an even number of values. This median issue only came up in this "
            "case and it doesn't feel appropriate to use the translation of the "
            "IDL median because we're dealing with a continuous set of data. "
            f"The skipped tests are: {skip_tests}"
        )

    h5_before = load(before_file)
    expected_obs = load(after_file)

    obs_in = h5_before["obs"]
    cal = h5_before["cal"]
    pyfhd_config = h5_before["pyfhd_config"]

    result_obs = vis_calibration_flag(obs_in, cal, pyfhd_config)

    # Check the values of tile_use and freq_use inside baseline_info
    assert np.array_equal(
        result_obs["baseline_info"]["freq_use"],
        expected_obs["baseline_info"]["freq_use"],
    )
    assert np.array_equal(
        result_obs["baseline_info"]["tile_use"],
        expected_obs["baseline_info"]["tile_use"],
    )
