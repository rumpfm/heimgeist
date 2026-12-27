"""Registry of all pipeline steps, in the order the user goes through them."""

from heimgeist.core.project import Project
from heimgeist.steps.architecture import ArchitectureStep
from heimgeist.steps.base import Step
from heimgeist.steps.base_model import BaseModelStep
from heimgeist.steps.data import DataStep
from heimgeist.steps.embeddings import EmbeddingsStep
from heimgeist.steps.tokenizer import TokenizerStep
from heimgeist.steps.training import TrainingStep

STEPS: list[Step] = [
    DataStep(),
    BaseModelStep(),
    TokenizerStep(),
    EmbeddingsStep(),
    ArchitectureStep(),
    TrainingStep(),
]

STEPS_BY_ID: dict[str, Step] = {s.id: s for s in STEPS}


def steps_for(project: Project) -> list[Step]:
    """The steps of a project, in order: they depend on its task and kind (from scratch or fine-tuning)."""
    return [s for s in STEPS if s.applies(project)]


__all__ = ["STEPS", "STEPS_BY_ID", "Step", "steps_for"]
