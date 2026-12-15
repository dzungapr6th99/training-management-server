"""NVIDIA GR00T NEW_EMBODIMENT configuration for the 44 absolute U8 joint targets."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

register_modality_config({
    "video": ModalityConfig(delta_indices=[0], modality_keys=["head"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["joints"]),
    "action": ModalityConfig(delta_indices=list(range(40)), modality_keys=["joints"], action_configs=[
        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
    ]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
