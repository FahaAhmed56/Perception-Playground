import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from perceptron import blobs, predict, separable, train, xor  # noqa: E402


def test_solves_separable_data_perfectly():
    X, y = blobs()
    w, b, mistakes, _ = train(X, y, epochs=100)
    assert mistakes[-1] == 0 and (predict(X, w, b) == y).all()


def test_never_solves_xor():
    X, y = xor()
    _, _, mistakes, _ = train(X, y, epochs=300)
    assert min(mistakes) > 0


def test_separability_check():
    assert separable(*blobs()) and not separable(*xor())


def test_and_gate_is_learnable_but_xor_gate_is_not():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    w, b, m, _ = train(X, np.array([0, 0, 0, 1]), epochs=100)          # AND
    assert m[-1] == 0
    _, _, m, _ = train(X, np.array([0, 1, 1, 0]), epochs=100)          # XOR
    assert m[-1] > 0
