# -*- coding: utf-8 -*-
"""This file implements a loader for APT data in the format of https://github.com/pschienbein/AtomicPolarTensor/blob/master/examples/liquid-water/05/train.xyz
Dipole data, box size and oxidation states are required for the AD-OS dipole model. 
"""

import re
from pinn.io import list_loader
import tensorflow as tf
import numpy as np

ds_spec = {
    'elems': {'dtype':  tf.int32,   'shape': [None]},
    'coord': {'dtype':  tf.float32, 'shape': [None, 3]},
    'apt': {'dtype': tf.float32, 'shape': [None, 3, 3]},
    'd_data': {'dtype':tf.float32, 'shape': [3]},
    'cell': {'dtype':tf.float32, 'shape': [3,3]},
    'oxidation': {'dtype':  tf.float32, 'shape': [None]} }

def get_frame_list(fname):
    import mmap, re
    r = re.compile(rb'\n\d')
    with open(fname) as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        indices = [match.span()[0]+1 for match in r.finditer(m)]
    return [0]+indices

def load_apt(filename, dipolefile, box, oxdict, **kwargs):
    dipoles = None
    if dipolefile is not None:
        dipoles = np.loadtxt(
            dipolefile, dtype=np.float32,
            usecols=(0, 1, 2), ndmin=2
        )

    @list_loader(ds_spec=ds_spec)
    def frame_loader(frame):
        from ase.data import atomic_numbers
        dipole = np.zeros(3, dtype=np.float32)
        if dipoles is not None:
            frame, dframe = frame
            dipole = dipoles[dframe]
        with open(filename, "r") as f:
            f.seek(frame)
            natoms = int(f.readline())
            coordlist = np.zeros([natoms, 3])
            apt = np.zeros([natoms, 3, 3])
            elems = np.zeros([natoms])
            ox = np.zeros([natoms])
            cell = np.array([
                [box[0], 0, 0],
                [0, box[1], 0],
                [0, 0, box[2]]
            ])
            line = f.readline()
            for i in range(natoms):
                line = f.readline()
                arr = line.split()
                coordlist[i, :] = (
                    float(arr[1]),
                    float(arr[2]),
                    float(arr[3])
                )
                elems[i] = atomic_numbers[arr[0]]
                ox[i] = oxdict[arr[0]]
                ind = 4
                for j in range(3):
                    for k in range(3):
                        apt[i, j, k] = float(arr[ind])
                        ind += 1
        return {
            'elems': elems,
            'coord': coordlist,
            'apt': apt,
            'd_data': dipole,
            'cell': cell,
            'oxidation': ox
        }
    frames = get_frame_list(filename)
    if dipoles is not None:
        if len(dipoles) != len(frames):
            raise ValueError(
                f"Number of dipoles ({len(dipoles)}) does not "
                f"match number of frames ({len(frames)})"
            )
        frames = list(zip(frames, range(len(frames))))
    return frame_loader(frames, **kwargs)