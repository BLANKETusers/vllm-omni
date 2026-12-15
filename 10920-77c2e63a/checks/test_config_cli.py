from pathlib import Path

import pytest
import torch
import yaml

from tests.diffusion.diffusion_kv.test_initialization import _od_config
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.entrypoints.utils import mark_serve_cli_args, prepare_stage_config_inputs
from vllm_omni.utils.tracking_parser import TrackingArgumentParser


@pytest.mark.parametrize("yaml_value", [True, False])
@pytest.mark.parametrize("flag", ["", "--enable-moe-lora", "--no-enable-moe-lora"])
def test_cli_stage_worker_gate(tmp_path: Path, yaml_value: bool, flag: str):
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="subparser"))
    parsed = parser.parse_args(["serve", "fake-model", "--omni"] + ([flag] if flag else []))
    mark_serve_cli_args(parsed)
    overrides = parsed.get_explicit_kwargs_dict()
    overrides = prepare_stage_config_inputs("fake-model", overrides, trust_remote_code=False, snapshot_model=False).kwargs
    data = {"pipeline": "hunyuan_image3_dit", "stages": [{"stage_id": 0, "enable_moe_lora": yaml_value}]}
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(data))
    stage = VllmOmniConfig.from_pipeline_config(
        resolve_pipeline_config("hunyuan_image3_dit"),
        deploy_config_path=str(path),
        cli_overrides=overrides,
    ).stage_by_id(0)
    args = _project_omni_stage_engine_args(stage)
    expected = yaml_value if not flag else flag == "--enable-moe-lora"
    assert args["enable_moe_lora"] is expected
    config = _od_config(
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        is_moe=True,
        lora_backend="peft",
        lora_path=None,
        enable_moe_lora=args["enable_moe_lora"],
    )
    worker = create_diffusion_vllm_config(torch.device("cpu"), config)
    assert (worker.lora_config is not None) is expected
