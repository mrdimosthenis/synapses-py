from dataclasses import dataclass
from typing import List

from functional.pipeline import Sequence


@dataclass(frozen=True)
class Attribute:
    key: str


@dataclass(frozen=True)
class DiscreteAttribute(Attribute):
    values: Sequence


@dataclass(frozen=True)
class ContinuousAttribute(Attribute):
    min: float
    max: float


Preprocessor = Sequence


@dataclass(frozen=True)
class AttributeSerialized:
    key: str


@dataclass(frozen=True)
class DiscreteAttributeSerialized(AttributeSerialized):
    values: List[str]


@dataclass(frozen=True)
class ContinuousAttributeSerialized(AttributeSerialized):
    min: float
    max: float
