import json
from typing import Callable, List, Tuple

from functional import seq
from functional.pipeline import Sequence

from synapses_py.model import utilities
from synapses_py.model.net_elems import layer
from synapses_py.model.net_elems.activation import Activation
from synapses_py.model.net_elems.layer import Layer, LayerSerialized

Network = Sequence


# public
def init(layer_sizes: Sequence,
         activation_f: Callable[[int], Activation],
         weight_init_f: Callable[[int], float]
         ) -> Network:
    sizes = utilities.lazy_realization(layer_sizes)
    return realized(
        sizes
        .zip(sizes.tail())
        .zip_with_index()
        .map(lambda item:
             layer.init(
                 item[0][0],
                 item[0][1],
                 activation_f(item[1]),
                 lambda index=item[1]: weight_init_f(index)
             ))
    )


# public
def output(input_val: Sequence,
           network_val: Network
           ) -> Sequence:
    return network_val.fold_left(
        input_val,
        lambda acc, layer_val: layer.output(acc, layer_val)
    )


def fed_forward_acc_f(already_fed: Sequence,
                      next_layer: Layer
                      ) -> Sequence:
    (last_input, last_layer) = already_fed.head()
    next_input = layer.output(last_input, last_layer)
    return utilities.lazy_cons((next_input, next_layer), already_fed)


def fed_forward(input_val: Sequence,
                network_val: Network
                ) -> Sequence:
    init_feed = seq([(input_val, network_val.head())])
    return network_val \
        .tail() \
        .fold_left(
            init_feed,
            lambda acc, next_layer: fed_forward_acc_f(acc, next_layer)
        )


def back_propagated_acc_f(learning_rate: float,
                          errors_with_already_propagated: Tuple[Sequence, Sequence],
                          input_with_layer: Tuple[Sequence, Layer]
                          ) -> Tuple[Sequence, Sequence]:
    (errors_val, already_propagated) = errors_with_already_propagated
    (last_input, last_layer) = input_with_layer
    last_output_with_errors = layer \
        .output(last_input, last_layer) \
        .zip(errors_val)
    (next_errors, propagated_layer) = layer.back_propagated(
        learning_rate,
        last_input,
        last_output_with_errors,
        last_layer
    )
    next_already_propagated = utilities \
        .lazy_cons(propagated_layer, already_propagated)
    return next_errors, next_already_propagated


def back_propagated(learning_rate: float,
                    expected_output: Sequence,
                    reversed_inputs_with_layers: Sequence
                    ) -> Tuple[Sequence, Network]:
    (last_input, last_layer) = reversed_inputs_with_layers.head()
    output_val = layer.output(last_input, last_layer)
    errors_val = output_val \
        .zip(expected_output) \
        .map(lambda pair: pair[0] - pair[1])
    output_with_errors = output_val.zip(errors_val)
    (init_errors, first_propagated) = layer.back_propagated(
        learning_rate,
        last_input,
        output_with_errors,
        last_layer
    )
    init_acc = (init_errors, seq([first_propagated]))
    return reversed_inputs_with_layers \
        .tail() \
        .fold_left(
            init_acc,
            lambda acc, input_with_layer:
            back_propagated_acc_f(learning_rate, acc, input_with_layer)
        )


def errors_with_fit_net(learning_rate: float,
                        input_val: Sequence,
                        expected_output: Sequence,
                        network_val: Network
                        ) -> Tuple[Sequence, Network]:
    return back_propagated(
        learning_rate,
        expected_output,
        fed_forward(input_val, network_val)
    )


# public
def errors(learning_rate: float,
           input_val: Sequence,
           expected_output: Sequence,
           network_val: Network
           ) -> Sequence:
    return errors_with_fit_net(
        learning_rate,
        input_val,
        expected_output,
        network_val
    )[0]


# public
def fit(learning_rate: float,
        input_val: Sequence,
        expected_output: Sequence,
        network_val: Network
        ) -> Network:
    return realized(
        errors_with_fit_net(
            learning_rate,
            input_val,
            expected_output,
            network_val
        )[1]
    )


def realized(network_val: Network) -> Network:
    return utilities.lazy_realization(
        network_val.map(lambda layer_val: layer.realized(layer_val))
    )


NetworkSerialized = List[LayerSerialized]


def serialized(network_val: Network) -> NetworkSerialized:
    return network_val \
        .map(lambda layer_val: layer.serialized(layer_val)) \
        .to_list()


# public
def to_json(network_val: Network) -> str:
    return json.dumps(
        serialized(network_val),
        separators=(',', ':'),
        cls=utilities.EnhancedJSONEncoder
    )


def deserialized(network_serialized: NetworkSerialized) -> Network:
    return seq(network_serialized) \
        .map(lambda layer_serialized: layer.deserialized(layer_serialized))


# public
def of_json(s: str) -> Network:
    return realized(deserialized(json.loads(s)))
