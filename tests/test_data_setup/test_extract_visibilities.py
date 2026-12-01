from os import environ as env
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

from pyfhd.data_setup.uvfits import extract_visibilities
from pyfhd.pyfhd_tools.test_utils import get_savs


@pytest.fixture
def data_dir():
    return Path(env.get("PYFHD_TEST_PATH"), "data_setup", "uvfits_read/")


@pytest.fixture
def uvfits_dir():
    return Path(env.get("PYFHD_TEST_PATH"), "data_setup", "uvfits/")


def test_1061316296(data_dir, uvfits_dir):
    # TODO: This test could be done with a uvfits file in the pyuvdata test data
    pyfhd_config = np.load(Path(data_dir, "config.npy"), allow_pickle=True).item()
    pyfhd_config["input_path"] = Path(uvfits_dir, "1061316296")

    uvfits_path = Path(pyfhd_config["input_path"], pyfhd_config["obs_id"] + ".uvfits")
    vis_arr, vis_weights = extract_visibilities(
        uvfits_path=uvfits_path, n_pol=pyfhd_config["n_pol"]
    )

    output = get_savs(data_dir, "output.sav")

    for pol_i in range(pyfhd_config["n_pol"]):
        expected_vis_arr = output["vis_arr"][pol_i].transpose()
        expected_vis_weights = output["vis_weights"][pol_i].transpose()
        npt.assert_allclose(vis_arr[pol_i, :, :], expected_vis_arr)
        npt.assert_allclose(vis_weights[pol_i, :, :], expected_vis_weights)
