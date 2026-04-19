import os
from pathlib import Path
from .clip_encoder import CLIPVisionTower
from .eva_vit import EVAVisionTowerLavis

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | None) -> str | None:
    if path is None or os.path.isabs(path):
        return path

    if os.path.exists(path):
        return path

    repo_path = REPO_ROOT / path
    if repo_path.exists():
        return str(repo_path)

    return path


def build_vision_tower(vision_tower_cfg, **kwargs):
    vision_tower = _resolve_repo_path(
        getattr(vision_tower_cfg, 'mm_vision_tower', getattr(vision_tower_cfg, 'vision_tower', None))
    )
    image_processor = _resolve_repo_path(
        getattr(vision_tower_cfg, 'image_processor', getattr(vision_tower_cfg, 'image_processor', "./model_zoo/OpenAI/clip-vit-large-patch14"))
    )
    is_absolute_path_exists = os.path.exists(vision_tower)
    
    if not is_absolute_path_exists:
        raise ValueError(f'Not find vision tower: {vision_tower}')
    
    if "openai" in vision_tower.lower() or "laion" in vision_tower.lower():
        return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
    elif "lavis" in vision_tower.lower() or "eva" in vision_tower.lower():
        return EVAVisionTowerLavis(vision_tower, image_processor, args=vision_tower_cfg, **kwargs)
    else:
        raise ValueError(f'Unknown vision tower: {vision_tower}')
    
