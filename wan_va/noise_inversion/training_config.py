"""Validated optimizer and evaluation settings shared by planning and training."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrainingHyperparameters:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    validate_every: int = 100

    @classmethod
    def from_settings(cls, settings):
        names = ("learning_rate", "weight_decay", "validate_every")
        result = cls(**{name: settings[name] for name in names if name in settings})
        result.validate()
        return result

    def validate(self):
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        if (
            isinstance(self.validate_every, bool)
            or not isinstance(self.validate_every, int)
            or self.validate_every < 1
        ):
            raise ValueError("Validation interval must be a positive integer")
