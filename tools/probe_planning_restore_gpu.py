"""Original recompute/cold/restored policies under source-bound restart admission."""
from planning_probe_support import PlanningProfiles


def main():
    from probe_training_startup_gpu import main as probe
    with PlanningProfiles() as profiles:probe(profiles)


if __name__=='__main__':main()
