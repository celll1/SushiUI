"""FLUX.2's BFL-calibrated target-token schedule, shared by every sampler."""
from core.inference.flow_schedules import set_flow_timesteps, validate_steps


def compute_empirical_mu(image_seq_len, num_steps):
    validate_steps(num_steps)
    if isinstance(image_seq_len, bool) or not isinstance(image_seq_len, int) or image_seq_len < 1:
        raise ValueError('FLUX.2 target token count must be a positive integer')
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def prepare_schedule(scheduler, steps, target_tokens, device):
    return set_flow_timesteps(scheduler, steps, device=device,
                              mu=compute_empirical_mu(target_tokens, steps))
