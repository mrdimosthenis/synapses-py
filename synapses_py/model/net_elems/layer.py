from typing import Callable, List, Tuple

from functional import seq
from functional.pipeline import Sequence

from synapses_py.model import utilities
from synapses_py.model.net_elems import neuron
from synapses_py.model.net_elems.activation import Activation
from synapses_py.model.net_elems.neuron import NeuronSerialized

Layer = Sequence


def init(input_size: int,
         output_size: int,
         activation_f: Activation,
         weight_init_f: Callable[[], float]
         ) -> Layer:
    return seq \
        .range(output_size) \
        .map(lambda _: neuron.init(input_size, activation_f, weight_init_f))


def output(input_val: Sequence, layer_val: Layer) -> Sequence:
    input_val = utilities.lazy_realization(input_val)
    return utilities.lazy_realization(
        layer_val.map(lambda neuron_val: neuron.output(input_val, neuron_val))
    )


def back_propagated(learning_rate: float,
                    input_val: Sequence,
                    output_with_errors: Sequence,
                    layer: Layer
                    ) -> Tuple[Sequence, Layer]:
    input_val = utilities.lazy_realization(input_val)
    results = output_with_errors \
        .zip(layer) \
        .map(lambda pair:
             neuron.back_propagated(
                 learning_rate,
                 input_val,
                 pair[0],
                 pair[1]
             ))
    (errors_multi, new_neurons) = utilities.lazy_unzip(results)
    initial_errors = seq([0.0] * input_val.size())
    in_errors = errors_multi.fold_left(
        initial_errors,
        lambda acc, errors:
        acc.zip(errors).map(lambda pair: pair[0] + pair[1])
    )
    return utilities.lazy_realization(in_errors), new_neurons


def realized(layer_val: Layer) -> Layer:
    return utilities.lazy_realization(
        layer_val.map(lambda neuron_val:
                      neuron.Neuron(
                          neuron_val.activation_f,
                          utilities.lazy_realization(neuron_val.weights)
                      ))
    )


LayerSerialized = List[NeuronSerialized]


def serialized(layer_val: Layer) -> LayerSerialized:
    return layer_val \
        .map(lambda neuron_val: neuron.serialized(neuron_val)) \
        .to_list()


def deserialized(layer_serialized: LayerSerialized) -> Layer:
    return seq(layer_serialized) \
        .map(lambda neuron_serialized: neuron.deserialized(neuron_serialized))
