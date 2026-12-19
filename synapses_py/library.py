import random
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from functional import seq

from synapses_py.model import draw, mathematics
from synapses_py.model.encoding import preprocessor
from synapses_py.model.encoding.serialization import Preprocessor
from synapses_py.model.net_elems import activation, network
from synapses_py.model.net_elems.activation import Activation
from synapses_py.model.net_elems.network import Network


class ActivationFunction:
    sigmoid: Activation = activation.sigmoid
    identity: Activation = activation.identity
    tanh: Activation = activation.tanh
    leakyReLU: Activation = activation.leakyReLU


def seed_init_network(maybe_seed: Optional[int],
                      layers: List[int]
                      ) -> Network:
    layer_sizes = seq(layers)
    rnd = random.Random(maybe_seed) if maybe_seed is not None else random.Random()
    return network.init(
        layer_sizes,
        lambda _: activation.sigmoid,
        lambda _: 1.0 - 2.0 * rnd.random()
    )


def throw_if_input_not_match(network_val: Network,
                             input_values: List[float]) -> None:
    num_of_input_vals = len(input_values)
    input_layer_size = network_val \
        .head() \
        .head() \
        .weights \
        .size() - 1
    error_msg = (
        'the number of input values (' +
        str(num_of_input_vals) +
        ') does not match the size of the input layer (' +
        str(input_layer_size) +
        ')'
    )
    if num_of_input_vals != input_layer_size:
        raise ValueError(error_msg)


def throw_if_expected_not_match(network_val: Network,
                                expected_output: List[float]) -> None:
    num_of_expected_vals = len(expected_output)
    output_layer_size = network_val.last().size()
    error_msg = (
        'the number of expected values (' +
        str(num_of_expected_vals) +
        ') does not match the size of the output layer (' +
        str(output_layer_size) +
        ')'
    )
    if num_of_expected_vals != output_layer_size:
        raise ValueError(error_msg)


class NeuralNetwork:

    def __init__(self,
                 layers_or_json,
                 seed: Optional[int] = None,
                 activation_f: Optional[Callable[[int], ActivationFunction]] = None,
                 weight_init_f: Optional[Callable[[int], float]] = None):
        if isinstance(layers_or_json, str):
            if seed is not None or activation_f is not None or weight_init_f is not None:
                raise TypeError(
                    'JSON construction does not accept seed or initializer arguments'
                )
            self._contents = network.of_json(layers_or_json)
            return

        if callable(seed):
            if activation_f is None or weight_init_f is not None:
                raise TypeError(
                    'customized construction requires activation_f and weight_init_f'
                )
            activation_f, weight_init_f = seed, activation_f
            seed = None

        if activation_f is not None or weight_init_f is not None:
            if seed is not None or activation_f is None or weight_init_f is None:
                raise TypeError(
                    'customized construction requires activation_f and weight_init_f, without seed'
                )
            self._contents = network.init(seq(layers_or_json), activation_f, weight_init_f)
        else:
            if seed is not None and not isinstance(seed, int):
                raise TypeError('seed must be an int')
            self._contents = seed_init_network(seed, layers_or_json)

    def prediction(self, input_values: List[float]) -> List[float]:
        throw_if_input_not_match(self._contents, input_values)
        return network \
            .output(seq(input_values), self._contents) \
            .to_list()

    def errors(self,
               learning_rate: float,
               input_values: List[float],
               expected_output: List[float]
               ) -> List[float]:
        throw_if_input_not_match(self._contents, input_values)
        throw_if_expected_not_match(self._contents, expected_output)
        return network \
            .errors(
                learning_rate,
                seq(input_values),
                seq(expected_output),
                self._contents
            ) \
            .to_list()

    def fit(self,
            learning_rate: float,
            input_values: List[float],
            expected_output: List[float]
            ) -> None:
        throw_if_input_not_match(self._contents, input_values)
        throw_if_expected_not_match(self._contents, expected_output)
        self._contents = network.fit(
            learning_rate,
            seq(input_values),
            seq(expected_output),
            self._contents
        )

    def toJson(self) -> str:
        return network.to_json(self._contents)

    def toSvg(self) -> str:
        return draw.network_svg(self._contents)


class DataPreprocessor:

    def __init__(self,
                 keys_or_json,
                 datapoints: Optional[Iterable[Dict[str, str]]] = None):
        if isinstance(keys_or_json, str):
            if datapoints is not None:
                raise TypeError('JSON construction does not accept datapoints')
            self._contents: Preprocessor = preprocessor.of_json(keys_or_json)
        else:
            if datapoints is None:
                raise TypeError('datapoints are required when initializing from attributes')
            self._contents = preprocessor.init(keys_or_json, datapoints)

    def encodedDatapoint(self, datapoint: Dict[str, str]) -> List[float]:
        return preprocessor \
            .encode(datapoint, self._contents) \
            .to_list()

    def decodedDatapoint(self, encoded_values: List[float]) -> Dict[str, str]:
        return preprocessor \
            .decode(seq(encoded_values), self._contents)

    def toJson(self) -> str:
        return preprocessor.to_json(self._contents)


class Statistics:

    @staticmethod
    def rootMeanSquareError(
            expected_values_with_output_values:
            Iterable[Tuple[List[float], List[float]]]
    ) -> float:
        y_hats_with_ys = seq(expected_values_with_output_values) \
            .map(lambda pair: (seq(pair[0]), seq(pair[1])))
        return mathematics.root_mean_square_error(y_hats_with_ys)
