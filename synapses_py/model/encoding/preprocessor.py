import json
from typing import Dict, Iterable, List, Tuple

from functional import seq
from functional.pipeline import Sequence

from synapses_py.model import utilities
from synapses_py.model.encoding import continuous_attribute, discrete_attribute
from synapses_py.model.encoding.serialization import (
    Attribute,
    ContinuousAttribute,
    DiscreteAttribute,
    Preprocessor,
)


def updated_f(datapoint: Dict[str, str],
              attr: Attribute) -> Attribute:
    if isinstance(attr, DiscreteAttribute):
        return discrete_attribute.updated(datapoint, attr)
    if isinstance(attr, ContinuousAttribute):
        return continuous_attribute.updated(datapoint, attr)
    raise TypeError('Attribute is neither Discrete nor Continuous')


def realized_f(attr: Attribute) -> Attribute:
    if isinstance(attr, DiscreteAttribute):
        return discrete_attribute.realized(attr)
    if isinstance(attr, ContinuousAttribute):
        return attr
    raise TypeError('Attribute is neither Discrete nor Continuous')


def realized(preprocessor: Preprocessor) -> Preprocessor:
    return utilities.lazy_realization(
        preprocessor.map(lambda attr: realized_f(attr))
    )


def updated(datapoint: Dict[str, str],
            preprocessor: Preprocessor) -> Preprocessor:
    return preprocessor \
        .map(lambda attr: updated_f(datapoint, attr))


def init_f(key: str,
           is_discrete: bool,
           dataset_head: Dict[str, str]
           ) -> Attribute:
    if is_discrete:
        return DiscreteAttribute(
            key,
            seq([dataset_head[key]])
        )
    v = continuous_attribute.parse(dataset_head[key])
    return ContinuousAttribute(key, v, v)


# public
def init(keys_with_flags: Iterable[Tuple[str, bool]],
         dataset: Iterable[Dict[str, str]]
         ) -> Preprocessor:
    data = seq(dataset).cache()
    dataset_head = data.head()
    dataset_tail = data.tail()
    init_preprocessor = seq(keys_with_flags) \
        .map(lambda key_with_flag: init_f(
            key_with_flag[0],
            key_with_flag[1],
            dataset_head
        ))
    return realized(
        dataset_tail.fold_left(
            init_preprocessor,
            lambda acc, datapoint: updated(datapoint, acc)
        )
    )


def encode_f(datapoint: Dict[str, str],
             attr: Attribute) -> Sequence:
    if isinstance(attr, DiscreteAttribute):
        return discrete_attribute.encode(datapoint[attr.key], attr)
    if isinstance(attr, ContinuousAttribute):
        return continuous_attribute.encode(datapoint[attr.key], attr)
    raise TypeError('Attribute is neither Discrete nor Continuous')


# public
def encode(datapoint: Dict[str, str],
           preprocessor: Preprocessor
           ) -> Sequence:
    return preprocessor \
        .flat_map(lambda attr: encode_f(datapoint, attr))


def decode_acc_f(acc: Tuple[Sequence, Sequence],
                 attr: Attribute
                 ) -> Tuple[Sequence, Sequence]:
    (unprocessed_floats, processed_ks_vs) = acc
    if isinstance(attr, DiscreteAttribute):
        split_index = attr.values.size()
    elif isinstance(attr, ContinuousAttribute):
        split_index = 1
    else:
        raise TypeError('Attribute is neither Discrete nor Continuous')
    (encoded_values, next_floats) = utilities \
        .lazy_split_at(split_index, unprocessed_floats)
    if isinstance(attr, DiscreteAttribute):
        decoded_value = discrete_attribute.decode(encoded_values, attr)
    else:
        decoded_value = continuous_attribute.decode(encoded_values, attr)
    next_ks_vs = utilities \
        .lazy_cons((attr.key, decoded_value), processed_ks_vs)
    return next_floats, next_ks_vs


# public
def decode(encoded_datapoint: Sequence,
           preprocessor: Preprocessor
           ) -> Dict[str, str]:
    encoded_values = utilities.lazy_realization(encoded_datapoint)
    return preprocessor.fold_left(
        (encoded_values, seq([])),
        lambda acc, attr: decode_acc_f(acc, attr)
    )[1] \
        .to_dict()


def f_sharp_serialized_f(attr: Attribute) -> Dict:
    if isinstance(attr, DiscreteAttribute):
        return {
            'Case': 'SerializableDiscrete',
            'Fields': [discrete_attribute.serialized(attr)]
        }
    if isinstance(attr, ContinuousAttribute):
        return {
            'Case': 'SerializableContinuous',
            'Fields': [continuous_attribute.serialized(attr)]
        }
    raise TypeError('Attribute is neither Discrete nor Continuous')


def f_sharp_serialized(preprocessor: Preprocessor) -> List[Dict]:
    return preprocessor \
        .map(lambda attr: f_sharp_serialized_f(attr)) \
        .to_list()


# public
def to_json(preprocessor: Preprocessor) -> str:
    return json.dumps(
        f_sharp_serialized(preprocessor),
        separators=(',', ':'),
        cls=utilities.EnhancedJSONEncoder
    )


def f_sharp_deserialized_f(attr: Dict) -> Attribute:
    case = attr.get('Case')
    if case == 'SerializableDiscrete':
        return discrete_attribute.deserialized(attr['Fields'][0])
    if case == 'SerializableContinuous':
        return continuous_attribute.deserialized(attr['Fields'][0])
    raise ValueError(f'Unknown serialized attribute case: {case}')


def f_sharp_deserialized(preprocessor_serialized: List[Dict]) -> Preprocessor:
    return seq(preprocessor_serialized) \
        .map(lambda attr: f_sharp_deserialized_f(attr))


# public
def of_json(s: str) -> Preprocessor:
    return realized(
        f_sharp_deserialized(json.loads(s))
    )
