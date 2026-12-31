from dataclasses import dataclass

from omegaconf import MISSING, DictConfig, OmegaConf


@dataclass
class WandbConfig:
    entity: str = MISSING
    project: str = MISSING
    mode: str = MISSING
    experiment: str = MISSING


def validate_config(cfg: DictConfig, schema: type) -> DictConfig:

    from src.config.loss_space import ToyConfig
    from src.config.supervised import SupervisedConfig
    from src.config.tsfm import TsfmConfig

    validated = OmegaConf.merge(OmegaConf.structured(schema), cfg)
    if schema is ToyConfig:
        OmegaConf.to_container(validated, resolve=False, throw_on_missing=True)
    elif schema is TsfmConfig:
        common_fields = (
            "model",
            "device",
            "condition",
            "experiment_kind",
            "scale_assignment",
            "scale_b_low",
            "scale_b_high",
            "seed",
            "global_norm",
            "output_dir",
            "corpus",
            "window_index",
            "dataset_weights",
            "train",
            "wandb",
        )
        scalar_fields = {
            "model",
            "device",
            "condition",
            "experiment_kind",
            "scale_assignment",
            "scale_b_low",
            "scale_b_high",
            "seed",
            "global_norm",
            "output_dir",
            "dataset_weights",
        }
        for field_name in common_fields:
            if field_name in scalar_fields:
                if OmegaConf.is_missing(validated, field_name):
                    validated[field_name]
            else:
                OmegaConf.to_container(
                    validated[field_name], resolve=False, throw_on_missing=True
                )
        OmegaConf.to_container(
            validated[cfg.model], resolve=False, throw_on_missing=True
        )
    elif schema is SupervisedConfig:
        fields = (
            "model",
            "condition",
            "normalization",
            "frequency",
            "device",
            "seed",
            "output_dir",
        )
        for field_name in fields:
            if OmegaConf.is_missing(validated, field_name):
                validated[field_name]
        for field_name in ("data", "train", "wandb"):
            OmegaConf.to_container(
                validated[field_name], resolve=False, throw_on_missing=True
            )
    else:
        raise TypeError(f"unsupported config schema {schema!r}")
    return cfg
