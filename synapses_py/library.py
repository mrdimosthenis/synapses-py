"""Public API for creating, training and using Synapses models."""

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
    """Activation functions that can be assigned to neurons.

    Attributes:
        sigmoid: Sigmoid activation, mapping inputs to values in (0, 1).
        identity: Identity (linear) activation.
        tanh: Hyperbolic tangent activation, mapping inputs to (-1, 1).
        leakyReLU: Leaky ReLU activation (0.01 * x for negative inputs, x
            otherwise).
    """

    sigmoid: Activation = activation.sigmoid
    identity: Activation = activation.identity
    tanh: Activation = activation.tanh
    leakyReLU: Activation = activation.leakyReLU


def seed_init_network(maybe_seed: Optional[int],
                      layers: List[int]
                      ) -> Network:
    """Creates a sigmoid network with random or seeded weights.

    Args:
        maybe_seed: Optional random seed. If `None`, weights are random.
        layers: Layer sizes from input to output.

    Returns:
        A realized network.
    """
    layer_sizes = seq(layers)
    rnd = random.Random(maybe_seed) if maybe_seed is not None else random.Random()
    return network.init(
        layer_sizes,
        lambda _: activation.sigmoid,
        lambda _: 1.0 - 2.0 * rnd.random()
    )


def throw_if_input_not_match(network_val: Network,
                             input_values: List[float]) -> None:
    """Validates that the input length matches the input layer size.

    Args:
        network_val: The network to inspect.
        input_values: Input values to validate.

    Raises:
        ValueError: If the input length does not match the input layer size.
    """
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
    """Validates that the expected output length matches the output layer size.

    Args:
        network_val: The network to inspect.
        expected_output: Expected output values to validate.

    Raises:
        ValueError: If the expected output length does not match the output
            layer size.
    """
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
    """A fully connected feed-forward neural network.

    A network can be created randomly, with a reproducible seed, with custom
    activation and weight initialization functions, or from its JSON
    representation.

    Training functions update the network in place.

    Examples:
        ```python
        network = NeuralNetwork([4, 6, 5, 3], seed=1000)
        prediction = network.prediction([1.0, 0.5, 0.25, 0.75])
        network.fit(0.5, [1.0, 0.5, 0.25, 0.75], [0.0, 1.0, 0.0])
        ```
    """

    def __init__(self,
                 layers_or_json,
                 seed: Optional[int] = None,
                 activation_f: Optional[Callable[[int], ActivationFunction]] = None,
                 weight_init_f: Optional[Callable[[int], float]] = None):
        """Creates a neural network.

        Args:
            layers_or_json: Either a list of layer sizes or a JSON string
                produced by `toJson`.
            seed: Optional integer seed for reproducible random weights. Can
                only be combined with layer sizes.
            activation_f: Optional function receiving a zero-based layer index
                and returning an activation function for that layer.
            weight_init_f: Optional function receiving a zero-based layer index
                and returning a weight for each synapse in that layer.

        Raises:
            TypeError: If an invalid combination of constructor arguments is
                supplied.

        Examples:
            ```python
            random_net = NeuralNetwork([2, 3, 1])
            seeded_net = NeuralNetwork([2, 3, 1], seed=1000)
            loaded_net = NeuralNetwork(json_data)
            ```
        """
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
        """Makes a prediction for the given input values.

        Args:
            input_values: One value per input node, matching the input layer
                size.

        Returns:
            One value per output node, matching the output layer size.

        Raises:
            ValueError: If the input length does not match the input layer size.
        """
        throw_if_input_not_match(self._contents, input_values)
        return network \
            .output(seq(input_values), self._contents) \
            .to_list()

    def errors(self,
               learning_rate: float,
               input_values: List[float],
               expected_output: List[float]
               ) -> List[float]:
        """Calculates backpropagated errors without modifying the network.

        Args:
            learning_rate: Learning rate parameter kept for API compatibility
                with `fit`; returned errors do not depend on it.
            input_values: One value per input node.
            expected_output: One expected value per output node.

        Returns:
            One error value per input node.

        Raises:
            ValueError: If the input or expected output length does not match
                the corresponding layer size.
        """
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
        """Adjusts the network weights to a single observation in place.

        Args:
            learning_rate: Controls how strongly weights are adjusted.
            input_values: One value per input node.
            expected_output: One expected value per output node.

        Raises:
            ValueError: If the input or expected output length does not match
                the corresponding layer size.
        """
        throw_if_input_not_match(self._contents, input_values)
        throw_if_expected_not_match(self._contents, expected_output)
        self._contents = network.fit(
            learning_rate,
            seq(input_values),
            seq(expected_output),
            self._contents
        )

    def toJson(self) -> str:
        """Returns the JSON representation of the network.

        Returns:
            The JSON representation as a string. It is compatible with the
            other Synapses implementations.
        """
        return network.to_json(self._contents)

    def toSvg(self) -> str:
        """Returns an SVG drawing of the network.

        Returns:
            The SVG drawing as a string. The color of each neuron depends on
            its activation function and synapse opacity depends on weight.
        """
        return draw.network_svg(self._contents)


class DataPreprocessor:
    """Encodes and decodes datapoints.

    Discrete attributes are one-hot encoded and continuous attributes are
    min-max normalized. The encoded value order follows the attribute order
    passed to the constructor.

    Examples:
        ```python
        preprocessor = DataPreprocessor(
            [('petal_length', False), ('species', True)],
            datapoints
        )
        encoded = preprocessor.encodedDatapoint(datapoint)
        decoded = preprocessor.decodedDatapoint(encoded)
        ```
    """

    def __init__(self,
                 keys_or_json,
                 datapoints: Optional[Iterable[Dict[str, str]]] = None):
        """Creates a data preprocessor.

        Args:
            keys_or_json: Either a list of `(attribute_name, is_discrete)`
                pairs or a JSON string produced by `toJson`.
            datapoints: An iterable of string-valued datapoint dictionaries
                used to infer discrete values and continuous ranges. Required
                when creating from attributes.

        Raises:
            TypeError: If an invalid combination of arguments is supplied.
        """
        if isinstance(keys_or_json, str):
            if datapoints is not None:
                raise TypeError('JSON construction does not accept datapoints')
            self._contents: Preprocessor = preprocessor.of_json(keys_or_json)
        else:
            if datapoints is None:
                raise TypeError('datapoints are required when initializing from attributes')
            self._contents = preprocessor.init(keys_or_json, datapoints)

    def encodedDatapoint(self, datapoint: Dict[str, str]) -> List[float]:
        """Encodes a datapoint into values between 0.0 and 1.0.

        Args:
            datapoint: A dictionary mapping attribute names to string values.

        Returns:
            Encoded values in attribute order.
        """
        return preprocessor \
            .encode(datapoint, self._contents) \
            .to_list()

    def decodedDatapoint(self, encoded_values: List[float]) -> Dict[str, str]:
        """Decodes encoded values back into a string-valued datapoint.

        Args:
            encoded_values: Encoded values in attribute order.

        Returns:
            A dictionary mapping attribute names to decoded string values.
        """
        return preprocessor \
            .decode(seq(encoded_values), self._contents)

    def toJson(self) -> str:
        """Returns the JSON representation of the preprocessor.

        Returns:
            The JSON representation as a string, compatible with the other
            Synapses implementations.
        """
        return preprocessor.to_json(self._contents)


class Statistics:
    """Evaluation metrics for neural networks."""

    @staticmethod
    def rootMeanSquareError(
            expected_values_with_output_values:
            Iterable[Tuple[List[float], List[float]]]
    ) -> float:
        """Returns the root-mean-square error (RMSE).

        Args:
            expected_values_with_output_values: An iterable of pairs containing
                expected and predicted output lists.

        Returns:
            The root-mean-square error.
        """
        y_hats_with_ys = seq(expected_values_with_output_values) \
            .map(lambda pair: (seq(pair[0]), seq(pair[1])))
        return mathematics.root_mean_square_error(y_hats_with_ys)
