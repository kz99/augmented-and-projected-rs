"""Read the v1 TSV columns once. Callers validate the parameters independently."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RoundParameters:
    fold_bits: int
    log_rate: int
    k: int
    n: int
    checks: int
    spacing: int
    window: int
    stride: int
    list_bits: int
    dimension: int
    ood_samples: int
    second_batch: int
    queries: int
    agreement: int
    loss: tuple[int, ...]

    @classmethod
    def parse(cls, text: str):
        *values, loss = text.split(',')
        if len(values) != 14:
            raise ValueError('Expected fourteen numeric stage fields and a loss schedule')
        losses = tuple(map(int, loss.split('/')))
        if len(losses) != int(values[0]) or '/'.join(map(str, losses)) != loss:
            raise ValueError('Expected one canonical loss value per binary fold')
        return cls(*map(int, values), loss=losses)


@dataclass(frozen=True)
class Plan:
    family: str
    variables: int
    initial_log_rate: int
    rounds: tuple[RoundParameters, ...]

    @classmethod
    def read(cls, path: Path):
        family, variables, log_rate, *stages = path.read_text().split()
        rounds = tuple(RoundParameters.parse(s) for s in stages)
        return cls(family, int(variables), int(log_rate), rounds)

    def render(self):
        """The v1 transcript commits to each separator in this serialization."""
        fields = [self.family, str(self.variables), str(self.initial_log_rate)]
        for s in self.rounds:
            row = (s.fold_bits, s.log_rate, s.k, s.n, s.checks, s.spacing, s.window,
                   s.stride, s.list_bits, s.dimension, s.ood_samples, s.second_batch,
                   s.queries, s.agreement, '/'.join(map(str, s.loss)))
            fields.append(','.join(map(str, row)))
        return '\t'.join(fields) + '\n'
