"""Fit-only model selection keeps public holdout prompts independent."""
import math

import torch

from .examples import evaluate


def split(rows):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row.get('prompt'), []).append(index)
    selected, reused = set(), False
    for indices in groups.values():
        if len(indices) >= 6:
            selected.update(indices[i] for i in (0, len(indices)//2, len(indices)-1))
        else:
            selected.add(indices[len(indices)//2])
            reused |= len(indices) == 1
    validation = [row for i, row in enumerate(rows) if i in selected]
    fitting = [row for i, row in enumerate(rows) if i not in selected or len(groups[row.get('prompt')]) == 1]
    return fitting, validation, reused


class FitSelection:
    def __init__(self, model, rows, call):
        self.model, self.rows, self.call = model, rows, call
        self.parameters, self.state = {}, {}
        self.best = self.measure()
        self.best_score = self.score(self.best)
        self.selected_update = 0
        self.evaluations = 1

    def measure(self):
        return evaluate(self.model, self.rows, self.call)

    @staticmethod
    def score(metrics):
        score = max(item['relative_rms'] for item in metrics.values())
        if not math.isfinite(score):
            raise ValueError('Nonfinite fitting-only selection metric')
        return score

    def track(self, parameters):
        for parameter in parameters:
            key = id(parameter)
            if key not in self.parameters:
                self.parameters[key] = parameter
                self.state[key] = parameter.detach().cpu().clone()

    def consider(self, update):
        metrics = self.measure()
        self.evaluations += 1
        if self.score(metrics) < self.best_score:
            self.best, self.best_score = metrics, self.score(metrics)
            self.selected_update = update
            for key, parameter in self.parameters.items():
                self.state[key].copy_(parameter.detach())
        return metrics

    def restore(self):
        with torch.no_grad():
            for key, parameter in self.parameters.items():
                parameter.copy_(self.state[key])

    def report(self):
        return dict(selected_update=self.selected_update, evaluations=self.evaluations,
                    snapshot_bytes=sum(value.numel()*value.element_size() for value in self.state.values()),
                    best=self.best)
