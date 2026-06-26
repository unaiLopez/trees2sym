from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


GRAVITATIONAL_CONSTANT = 6.674e-11
ELECTROSTATIC_CONSTANT = 8.9875517923e9
GAS_CONSTANT = 8.314462618
STANDARD_GRAVITY = 9.80665
SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class Dataset:
    mode: str
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    feature_ranges: tuple[tuple[float, float], ...]
    target_name: str

    def evaluate_source(self, X: np.ndarray) -> np.ndarray:
        return evaluate_formula(self.mode, X)


FormulaEvaluator = Callable[[np.ndarray], np.ndarray]


def _as_feature_matrix(X: np.ndarray) -> np.ndarray:
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return matrix


def generate_hooke_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    spring_constant = rng.uniform(10, 100, n_samples)
    displacement = rng.uniform(-2, 2, n_samples)

    X = np.column_stack([spring_constant, displacement])
    y = -spring_constant * displacement

    return Dataset(
        mode="hooke",
        X=X,
        y=y,
        feature_names=("k", "x"),
        feature_ranges=((10.0, 100.0), (-2.0, 2.0)),
        target_name="F",
    )


def generate_gravity_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)

    mass_1 = rng.uniform(1e3, 1e6, n_samples)
    mass_2 = rng.uniform(1e3, 1e6, n_samples)
    distance = rng.uniform(1, 1000, n_samples)

    X = np.column_stack([mass_1, mass_2, distance])
    y = GRAVITATIONAL_CONSTANT * (mass_1 * mass_2) / (distance**2)

    return Dataset(
        mode="gravity",
        X=X,
        y=y,
        feature_names=("m1", "m2", "r"),
        feature_ranges=((1e3, 1e6), (1e3, 1e6), (1.0, 1000.0)),
        target_name="F",
    )


def generate_newton_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    mass = rng.uniform(0.1, 1000.0, n_samples)
    acceleration = rng.uniform(-50.0, 50.0, n_samples)

    X = np.column_stack([mass, acceleration])
    y = mass * acceleration

    return Dataset(
        mode="newton",
        X=X,
        y=y,
        feature_names=("m", "a"),
        feature_ranges=((0.1, 1000.0), (-50.0, 50.0)),
        target_name="F",
    )


def generate_ohm_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    current = rng.uniform(0.1, 20.0, n_samples)
    resistance = rng.uniform(0.1, 1000.0, n_samples)

    X = np.column_stack([current, resistance])
    y = current * resistance

    return Dataset(
        mode="ohm",
        X=X,
        y=y,
        feature_names=("I", "R"),
        feature_ranges=((0.1, 20.0), (0.1, 1000.0)),
        target_name="V",
    )


def generate_kinetic_energy_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    mass = rng.uniform(0.1, 1000.0, n_samples)
    velocity = rng.uniform(-100.0, 100.0, n_samples)

    X = np.column_stack([mass, velocity])
    y = 0.5 * mass * velocity**2

    return Dataset(
        mode="kinetic_energy",
        X=X,
        y=y,
        feature_names=("m", "v"),
        feature_ranges=((0.1, 1000.0), (-100.0, 100.0)),
        target_name="E",
    )


def generate_einstein_energy_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    mass = rng.uniform(1e-9, 1e-3, n_samples)

    X = mass.reshape(-1, 1)
    y = mass * SPEED_OF_LIGHT**2

    return Dataset(
        mode="einstein_energy",
        X=X,
        y=y,
        feature_names=("m",),
        feature_ranges=((1e-9, 1e-3),),
        target_name="E",
    )


def generate_ideal_gas_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    amount = rng.uniform(0.1, 20.0, n_samples)
    temperature = rng.uniform(200.0, 1200.0, n_samples)
    volume = rng.uniform(0.05, 10.0, n_samples)

    X = np.column_stack([amount, temperature, volume])
    y = GAS_CONSTANT * amount * temperature / volume

    return Dataset(
        mode="ideal_gas",
        X=X,
        y=y,
        feature_names=("n", "T", "V"),
        feature_ranges=((0.1, 20.0), (200.0, 1200.0), (0.05, 10.0)),
        target_name="P",
    )


def generate_coulomb_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    charge_1 = rng.uniform(1e-9, 1e-6, n_samples)
    charge_2 = rng.uniform(1e-9, 1e-6, n_samples)
    distance = rng.uniform(0.05, 10.0, n_samples)

    X = np.column_stack([charge_1, charge_2, distance])
    y = ELECTROSTATIC_CONSTANT * charge_1 * charge_2 / distance**2

    return Dataset(
        mode="coulomb",
        X=X,
        y=y,
        feature_names=("q1", "q2", "r"),
        feature_ranges=((1e-9, 1e-6), (1e-9, 1e-6), (0.05, 10.0)),
        target_name="F",
    )


def generate_pendulum_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    length = rng.uniform(0.05, 20.0, n_samples)

    X = length.reshape(-1, 1)
    y = 2.0 * np.pi * np.sqrt(length / STANDARD_GRAVITY)

    return Dataset(
        mode="pendulum",
        X=X,
        y=y,
        feature_names=("L",),
        feature_ranges=((0.05, 20.0),),
        target_name="T",
    )


def generate_wave_speed_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    frequency = rng.uniform(0.1, 1000.0, n_samples)
    wavelength = rng.uniform(0.01, 100.0, n_samples)

    X = np.column_stack([frequency, wavelength])
    y = frequency * wavelength

    return Dataset(
        mode="wave_speed",
        X=X,
        y=y,
        feature_names=("f", "wavelength"),
        feature_ranges=((0.1, 1000.0), (0.01, 100.0)),
        target_name="v",
    )


def generate_hydrostatic_pressure_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    density = rng.uniform(700.0, 1300.0, n_samples)
    depth = rng.uniform(0.0, 100.0, n_samples)

    X = np.column_stack([density, depth])
    y = density * STANDARD_GRAVITY * depth

    return Dataset(
        mode="hydrostatic_pressure",
        X=X,
        y=y,
        feature_names=("rho", "h"),
        feature_ranges=((700.0, 1300.0), (0.0, 100.0)),
        target_name="P",
    )


DATASET_GENERATORS: dict[str, Callable[..., Dataset]] = {
    "hooke": generate_hooke_data,
    "gravity": generate_gravity_data,
    "newton": generate_newton_data,
    "ohm": generate_ohm_data,
    "kinetic_energy": generate_kinetic_energy_data,
    "einstein_energy": generate_einstein_energy_data,
    "ideal_gas": generate_ideal_gas_data,
    "coulomb": generate_coulomb_data,
    "pendulum": generate_pendulum_data,
    "wave_speed": generate_wave_speed_data,
    "hydrostatic_pressure": generate_hydrostatic_pressure_data,
}


FORMULA_EVALUATORS: dict[str, FormulaEvaluator] = {
    "hooke": lambda matrix: -matrix[:, 0] * matrix[:, 1],
    "gravity": lambda matrix: GRAVITATIONAL_CONSTANT
    * (matrix[:, 0] * matrix[:, 1])
    / (matrix[:, 2] ** 2),
    "newton": lambda matrix: matrix[:, 0] * matrix[:, 1],
    "ohm": lambda matrix: matrix[:, 0] * matrix[:, 1],
    "kinetic_energy": lambda matrix: 0.5 * matrix[:, 0] * matrix[:, 1] ** 2,
    "einstein_energy": lambda matrix: matrix[:, 0] * SPEED_OF_LIGHT**2,
    "ideal_gas": lambda matrix: GAS_CONSTANT * matrix[:, 0] * matrix[:, 1] / matrix[:, 2],
    "coulomb": lambda matrix: ELECTROSTATIC_CONSTANT
    * matrix[:, 0]
    * matrix[:, 1]
    / matrix[:, 2] ** 2,
    "pendulum": lambda matrix: 2.0 * np.pi * np.sqrt(matrix[:, 0] / STANDARD_GRAVITY),
    "wave_speed": lambda matrix: matrix[:, 0] * matrix[:, 1],
    "hydrostatic_pressure": lambda matrix: matrix[:, 0] * STANDARD_GRAVITY * matrix[:, 1],
}


class DatasetRegistry:
    """Load registered benchmark datasets and evaluate their source formulas."""

    def __init__(
        self,
        generators: dict[str, Callable[..., Dataset]],
        evaluators: dict[str, FormulaEvaluator],
    ) -> None:
        self._generators = generators
        self._evaluators = evaluators

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(self._generators)

    def load(self, mode: str, *, n_samples: int = 5000, seed: int = 42) -> Dataset:
        try:
            generator = self._generators[mode]
        except KeyError as error:
            raise self._unknown_mode_error() from error

        return generator(n_samples=n_samples, seed=seed)

    def evaluate(self, mode: str, X: np.ndarray) -> np.ndarray:
        try:
            evaluator = self._evaluators[mode]
        except KeyError as error:
            raise self._unknown_mode_error() from error

        return evaluator(_as_feature_matrix(X))

    def sample(self, mode: str, n_samples: int, *, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
        template = self.load(mode, n_samples=1, seed=seed)
        rng = np.random.default_rng(seed)
        columns = [
            rng.uniform(lower, upper, n_samples)
            for lower, upper in template.feature_ranges
        ]
        X = np.column_stack(columns)
        return X, template.evaluate_source(X)

    def _unknown_mode_error(self) -> ValueError:
        valid_modes = ", ".join(self.available)
        return ValueError(f"mode must be one of: {valid_modes}")


DATASET_REGISTRY = DatasetRegistry(DATASET_GENERATORS, FORMULA_EVALUATORS)
AVAILABLE_DATASETS = DATASET_REGISTRY.available


def load_dataset(mode: str, n_samples: int = 5000, seed: int = 42) -> Dataset:
    return DATASET_REGISTRY.load(mode, n_samples=n_samples, seed=seed)


def evaluate_formula(mode: str, X: np.ndarray) -> np.ndarray:
    return DATASET_REGISTRY.evaluate(mode, X)


def sample_domain(
    mode: str,
    n_samples: int,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    return DATASET_REGISTRY.sample(mode, n_samples, seed=seed)
