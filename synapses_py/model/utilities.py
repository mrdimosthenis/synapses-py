import dataclasses
import json
from typing import Tuple, TypeVar

from functional import seq
from functional.pipeline import Sequence

T = TypeVar('T')


def lazy_cons(x: T, xs: Sequence) -> Sequence:
    return seq([x]) + xs


def lazy_unzip(ls: Sequence) -> Tuple[Sequence, Sequence]:
    return (
        ls.map(lambda pair: pair[0]),
        ls.map(lambda pair: pair[1]),
    )


def lazy_split_at(n: int,
                  ls: Sequence
                  ) -> Tuple[Sequence, Sequence]:
    return ls.take(n), ls.drop(n)


def lazy_realization(ls: Sequence) -> Sequence:
    return seq(ls.to_list())


class EnhancedJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        return super().default(o)
