"""The per-cause crash flags NavEnv._get_dones puts in pre_reset_state, in one place for the env and eval_core.py.
No Isaac imports, so the evaluator can read it without the simulator."""
CRASH_CAUSES = ("crash_surface", "crash_contact", "crash_low", "crash_high", "crash_tilt")
