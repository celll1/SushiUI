"""Matched prefill profiles; constructor-only dry-run unless --execute is given."""
from prefill_probe_support import PrefillProfiles


def main():
    from probe_training_startup_gpu import main as startup_probe
    with PrefillProfiles() as profiles:startup_probe(profiles)


if __name__=='__main__':main()
