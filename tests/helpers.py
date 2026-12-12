# -*- coding: utf-8 -*-
"""Helper functions for tests"""

import os
import numpy as np
from helpers import *

this_dir = os.path.dirname(os.path.abspath(__file__))

# Example traivial dataset for testing purpose,
# In all trivial datasets, there are three atoms,
# sitting at (0, 0, 0), (1, 0, 0) and (1, 1, 0)


def get_trivial_qm9_ds():
    from glob import glob
    from pinn.io import load_qm9
    flist = glob('{}/examples/trivial.xyz'.format(this_dir))
    dataset = load_qm9(flist)
    return dataset


def get_trivial_runner_ds():
    from pinn.io import load_runner
    fname = '{}/examples/trivial.data'.format(this_dir)
    dataset = load_runner(fname)
    return dataset


def get_trivial_numpy():
    trivial_data = {
        'coord': np.array(
            [[0.0, 0.0, 0.0],
             [1.0, 0.0, 0.0],
             [1.0, 1.0, 0.0]], np.float32),
        'elems': np.array([1, 8, 1], np.int32),
        'cell': np.array(
            [[100.0, 0.0, 0.0],
             [0.0, 100.0, 0.0],
             [0.0, 0.0, 100.0]], np.float32),
        'e_data': np.array(11.0)
    }
    return trivial_data


def get_trivial_numpy_ds():
    import numpy as np
    from pinn.io import load_numpy
    data = get_trivial_numpy()
    data = {k: np.expand_dims(v, axis=0) for k, v in data.items()}
    dataset = load_numpy(data)
    return dataset
    trivial_data = {
        'coord': np.array(
            [[0.0, 0.0, 0.0],
             [1.0, 0.0, 0.0],
             [1.0, 1.0, 0.0]], np.float32),
        'elems': np.array([1, 8, 1], np.int32),
        'cell': np.array(
            [[100.0, 0.0, 0.0],
             [0.0, 100.0, 0.0],
             [0.0, 0.0, 100.0]], np.float32),
        'd_data': np.array(11.0),
        'apt': np.array(
            [[[0.5, 0.2, 0.3],
              [0.4, 0.5, 0.2],
              [0.07, 0.1, 0.5]],
             [[-1.1, 0.12, 0.13],
              [0.14, -1.2, 0.16],
              [-0.11, 0.18, -0.9]],
             [[0.5, 0.22, 0.23],
              [0.24, 0.5, 0.26],
              [0.27, 0.28, 0.5]]], np.float32),
        'oxidation': np.array([1.0, -2.0, 1.0], np.float32)
    }
    return trivial_data

def get_trivial_apt():
    trivial_data = {
        'coord': np.array(
            [[0.0, 0.0, 0.0],
             [1.0, 0.0, 0.0],
             [1.0, 1.0, 0.0]], np.float32),
        'elems': np.array([1, 8, 1], np.int32),
        'cell': np.array(
            [[100.0, 0.0, 0.0],
             [0.0, 100.0, 0.0],
             [0.0, 0.0, 100.0]], np.float32),
        'd_data': np.array([2,2,2], np.float32),
        'apt': np.array(
            [[[1,0,0],[0,1,0],[0,0,1]],
            [[-2,0,0],[0,-2,0],[0,0,-2]],
            [[1,0,0],[0,1,0],[0,0,1]]], np.float32),
        'oxidation': np.array([1.0, -2.0, 1.0], np.float32)
    }
    return trivial_data


def get_trivial_apt_ds():
    from pinn.io import load_apt
    box = [100.0, 100.0, 100.0]
    oxdict = {'H': 1.0, 'O': -2.0}
    apt_name = '{}/examples/bec_mol.xyz'.format(this_dir)
    dipole_name = '{}/examples/dipole_mol.dat'.format(this_dir)
    dataset = load_apt(apt_name, dipole_name, box=box, oxdict=oxdict)
    return dataset

