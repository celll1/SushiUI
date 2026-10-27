"""Z-Image's patch-token calibration; the loaded scheduler owns fixed shift."""
import math

from core.inference.flow_schedules import set_flow_timesteps
from core.zimage_utils import calculate_shift


def prepare_schedule(scheduler, steps, latent_height, latent_width, device):
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 2 or value % 2
           for value in (latent_height, latent_width)):
        raise ValueError('Z-Image requires positive even target latent dimensions')
    config = scheduler.config
    base = config.get('base_image_seq_len', 256)
    maximum = config.get('max_image_seq_len', 4096)
    if maximum <= base:
        raise ValueError('Z-Image maximum token calibration must exceed its base')
    mu = calculate_shift((latent_height // 2) * (latent_width // 2), base, maximum,
                         config.get('base_shift', 0.5), config.get('max_shift', 1.15))
    if not math.isfinite(mu):
        raise ValueError('Z-Image token calibration must be finite')
    return set_flow_timesteps(scheduler, steps, device=device, mu=mu)
