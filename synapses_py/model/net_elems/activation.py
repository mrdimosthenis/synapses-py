import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Activation:
    name: str
    f: Callable[[float], float]
    deriv: Callable[[float], float]
    inverse: Callable[[float], float]


def sigmoid_f(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


sigmoid = Activation(
    'sigmoid',
    sigmoid_f,
    lambda d: sigmoid_f(d) * (1.0 - sigmoid_f(d)),
    lambda y: math.log(y / (1.0 - y)),
)

identity = Activation(
    'identity',
    lambda x: x,
    lambda _: 1.0,
    lambda y: y,
)

tanh = Activation(
    'tanh',
    math.tanh,
    lambda d: 1.0 - math.tanh(d) * math.tanh(d),
    lambda y: 0.5 * math.log((1.0 + y) / (1.0 - y)),
)

leakyReLU = Activation(
    'leakyReLU',
    lambda x: 0.01 * x if x < 0.0 else x,
    lambda d: 0.01 if d < 0.0 else 1.0,
    lambda y: y / 0.01 if y < 0.0 else y,
)

ActivationSerialized = str


def serialized(activ_f: Activation) -> ActivationSerialized:
    return activ_f.name


def deserialized(s: ActivationSerialized) -> Activation:
    return {
        'sigmoid': sigmoid,
        'identity': identity,
        'tanh': tanh,
        'leakyReLU': leakyReLU,
    }[s]
