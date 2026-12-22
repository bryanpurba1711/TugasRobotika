"""Momentum residual and learned compensation."""
from copy import deepcopy
import warnings

import numpy as np
from scipy.signal import lfilter
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from dynamics import DT, NOMINAL


def gmo(data, gain):
    """Explicit Euler integral form with r[0]=0; no acceleration input."""
    q1, q2, v1, v2, u1, u2 = data[:, 1:7].T
    a, b, d = NOMINAL.inertia_terms
    h = b * np.sin(q2)
    m12 = d + b * np.cos(q2)
    p = np.column_stack(((a + 2 * b * np.cos(q2)) * v1 + m12 * v2,
                         m12 * v1 + d * v2))
    g1, g2 = NOMINAL.gravity_torque(q1, q2)
    beta = np.column_stack((
        u1 - g1 - NOMINAL.damping * v1,
        u2 - h * (v1 + v2) * v1 - g2 - NOMINAL.damping * v2,
    ))
    innovation = np.zeros_like(p)
    innovation[1:] = gain * (np.diff(p, axis=0) - DT * beta[:-1])
    return lfilter([1.0], [1.0, -(1.0 - DT * gain)], innovation, axis=0)


def filtered_external(data, gain):
    """GMO's ideal discrete response: torque at k affects residual at k+1."""
    delayed = np.zeros((len(data), 2))
    delayed[1:] = DT * gain * data[:-1, 7:9]
    return lfilter([1.0], [1.0, -(1.0 - DT * gain)], delayed, axis=0)


def smooth(values, seconds):
    """Causal exponential average, initialized at the first measurement."""
    pole = np.exp(-DT / seconds)
    initial = pole * values[:1]
    return lfilter([1-pole], [1, -pole], values, axis=0, zi=initial)[0]


def features(data, gain, residual):
    """Only proprioceptive measurements and past observer values enter the network."""
    q = data[:, 1:3]
    motor = data[:, 5:7] - NOMINAL.damping * data[:, 3:5]
    delayed_motor = np.vstack((motor[:1], motor[:-1]))
    return np.column_stack((np.sin(q), np.cos(q), data[:, 3:7],
                            residual, smooth(residual, .003), smooth(residual, .015),
                            smooth(residual, .08), smooth(residual, .45),
                            smooth(delayed_motor, .08), smooth(delayed_motor, .45)))


def training_arrays(runs, gain):
    inputs, targets = [], []
    for run in runs:
        residual = gmo(run, gain)
        reference = filtered_external(run, gain)
        # Retain every collision sample and its decay, subsample background.
        indices = np.flatnonzero((np.arange(len(run)) % 10 == 0) |
            (np.max(np.abs(reference), axis=1) > .05) | (run[:, 9] != 0))
        inputs.append(features(run, gain, residual)[indices])
        targets.append((residual-reference)[indices])
    return np.concatenate(inputs), np.concatenate(targets)


def train(train_data, validation_data, gain, seed):
    inputs, targets = training_arrays(train_data, gain)
    val_x, val_y = training_arrays(validation_data, gain)
    scaler = StandardScaler().fit(inputs)
    inputs, val_x = scaler.transform(inputs), scaler.transform(val_x)
    network = MLPRegressor(hidden_layer_sizes=(64, 64), solver="adam",
                           activation="relu", batch_size=256, alpha=.001,
                           learning_rate_init=0.001, random_state=seed)
    history = []
    best_error = float("inf")
    best_model = None
    best_epoch = 0
    for epoch in range(1, 41):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            network.partial_fit(inputs, targets)
        error = float(np.mean((network.predict(val_x) - val_y)**2))
        history.append((epoch, float(network.loss_ * 2), error))
        if error < best_error:
            best_error = error
            best_model = deepcopy(network)
            best_epoch = epoch
    return (scaler, best_model), history, best_epoch


def hybrid(data, gain, model):
    scaler, network = model
    residual = gmo(data, gain)
    return residual - network.predict(scaler.transform(features(data, gain, residual)))
