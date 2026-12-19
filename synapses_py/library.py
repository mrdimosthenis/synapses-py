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


NeuralNetwork = Network


def seed_init_network(maybe_seed: Optional[int],
                      layers: List[int]
                      ) -> NeuralNetwork:
    layer_sizes = seq(layers)
    rnd = random.Random(maybe_seed) if maybe_seed is not None else random.Random()
    return network.init(
        layer_sizes,
        lambda _: activation.sigmoid,
        lambda _: 1.0 - 2.0 * rnd.random()
    )


def throw_if_input_not_match(network_val: NeuralNetwork,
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


def throw_if_expected_not_match(network_val: NeuralNetwork,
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

    @staticmethod
    def init(layers: List[int]) -> NeuralNetwork:
        return seed_init_network(None, layers)

    @staticmethod
    def initWithSeed(seed_val: int,
                     layers: List[int]
                     ) -> NeuralNetwork:
        return seed_init_network(seed_val, layers)

    @staticmethod
    def customizedInit(layers: List[int],
                       activation_f: Callable[[int], ActivationFunction],
                       weight_init_f: Callable[[int], float]
                       ) -> NeuralNetwork:
        return network.init(
            seq(layers),
            activation_f,
            weight_init_f
        )

    @staticmethod
    def prediction(network_val: NeuralNetwork,
                   input_values: List[float]
                   ) -> List[float]:
        throw_if_input_not_match(network_val, input_values)
        return network \
            .output(seq(input_values), network_val) \
            .to_list()

    @staticmethod
    def errors(network_val: NeuralNetwork,
               learning_rate: float,
               input_values: List[float],
               expected_output: List[float]
               ) -> List[float]:
        throw_if_input_not_match(network_val, input_values)
        throw_if_expected_not_match(network_val, expected_output)
        return network \
            .errors(
                learning_rate,
                seq(input_values),
                seq(expected_output),
                network_val
            ) \
            .to_list()

    @staticmethod
    def fit(network_val: NeuralNetwork,
            learning_rate: float,
            input_values: List[float],
            expected_output: List[float]
            ) -> NeuralNetwork:
        throw_if_input_not_match(network_val, input_values)
        throw_if_expected_not_match(network_val, expected_output)
        return network.fit(
            learning_rate,
            seq(input_values),
            seq(expected_output),
            network_val
        )

    @staticmethod
    def toJson(network_val: NeuralNetwork) -> str:
        return network.to_json(network_val)

    @staticmethod
    def ofJson(json_val: str) -> NeuralNetwork:
        return network.of_json(json_val)

    @staticmethod
    def toSvg(network_val: NeuralNetwork) -> str:
        return draw.network_svg(network_val)


DataPreprocessor = Preprocessor


class DataPreprocessor:

    @staticmethod
    def init(keys_with_discrete_flags: List[Tuple[str, bool]],
             datapoints: Iterable[Dict[str, str]]
             ) -> DataPreprocessor:
        return preprocessor.init(
            keys_with_discrete_flags,
            datapoints
        )

    @staticmethod
    def encodedDatapoint(preprocessor_val: DataPreprocessor,
                         datapoint: Dict[str, str]
                         ) -> List[float]:
        return preprocessor \
            .encode(datapoint, preprocessor_val) \
            .to_list()

    @staticmethod
    def decodedDatapoint(preprocessor_val: DataPreprocessor,
                         encoded_values: List[float]
                         ) -> Dict[str, str]:
        return preprocessor \
            .decode(seq(encoded_values), preprocessor_val)

    @staticmethod
    def toJson(preprocessor_val: DataPreprocessor) -> str:
        return preprocessor.to_json(preprocessor_val)

    @staticmethod
    def ofJson(json_val: str) -> DataPreprocessor:
        return preprocessor.of_json(json_val)


class Statistics:

    @staticmethod
    def rootMeanSquareError(
            expected_values_with_output_values:
            Iterable[Tuple[List[float], List[float]]]
    ) -> float:
        y_hats_with_ys = seq(expected_values_with_output_values) \
            .map(lambda pair: (seq(pair[0]), seq(pair[1])))
        return mathematics.root_mean_square_error(y_hats_with_ys)
