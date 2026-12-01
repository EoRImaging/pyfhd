from os import environ as env
from pathlib import Path

import numpy as np
import pytest

from pyfhd.gridding.gridding_utils import conjugate_mirror
from pyfhd.io.pyfhd_io import load, save
from pyfhd.pyfhd_tools.test_utils import get_data_items


@pytest.fixture
def data_dir():
    return Path(env.get("PYFHD_TEST_PATH"), "gridding", "conjugate_mirror")


@pytest.fixture(scope="function", params=[1, 2, 3])
def number(request):
    return request.param


@pytest.fixture
def conjugate_file(data_dir, number):
    conjugate_file = Path(data_dir, f"test_{number}_{data_dir.name}.h5")

    if conjugate_file.exists():
        return conjugate_file

    input_array, conj_mirror_image = get_data_items(
        data_dir,
        f"visibility_grid_input_{number}.npy",
        f"visibility_grid_output_{number}.npy",
    )

    h5_save_dict = {"input": input_array, "conj_mirror_image": conj_mirror_image}

    save(conjugate_file, h5_save_dict, "file")

    return conjugate_file


def test_conjugate_mirror(conjugate_file: Path):
    # TODO: this test should not require any files. Rewrite with arrays.
    h5 = load(conjugate_file)
    image = conjugate_mirror(h5["input"])
    assert np.array_equal(image, h5["conj_mirror_image"])
