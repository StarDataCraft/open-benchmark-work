import numpy as np, stim, pathlib
DATA=pathlib.Path('/home/claude/oqc/data/qec')
P, D, ROUNDS = 0.005, 5, 5
def frozen_circuit(p=P, d=D):
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p)
def official_dem():
    return stim.DetectorErrorModel(DATA.joinpath('dem.txt').read_text())
def circuit_dem(decompose=True):
    return frozen_circuit().detector_error_model(decompose_errors=decompose)
def load_detectors():
    return np.load(DATA/'detectors.npy', allow_pickle=False).astype(np.uint8)
def sample(nshots, seed):
    """Validation data: same noise model, OUR OWN seed (never the official frozen seed)."""
    assert seed != 13, "seed 13 is the official frozen sampler seed - not used"
    det, obs = frozen_circuit().compile_detector_sampler(seed=seed).sample(
        nshots, separate_observables=True)
    return det.astype(np.uint8), obs[:,0].astype(np.uint8)
