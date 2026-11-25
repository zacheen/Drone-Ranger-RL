"""
Isaac Lab's Multirotor with its per-physics-step thruster model and thrust mixing replayed as a CUDA graph.

Multirotor.write_data_to_sim runs the thruster model (motor dynamics with RK4) and the allocation mixing as
many small kernels on every physics step. This subclass captures both once, replays them, and submits the
resulting wrench to PhysX outside the graph. The arithmetic is Isaac Lab's own and is unchanged.

The graph reads every buffer by address, so anything that replaces a thruster buffer such as curr_thrust,
tau_inc_s or thrust_const with a new tensor, rather than writing into it, goes unseen by the replay.
Isaac Lab's own resets write in place.
"""
import torch

from isaaclab_contrib.actuators import Thruster
from isaaclab_contrib.assets import Multirotor


class GraphedMultirotor(Multirotor):
    use_cuda_graph = True  # False, or a CPU device, runs Isaac Lab's eager path with the cached tensors below

    def _initialize_impl(self):
        super()._initialize_impl()
        # Isaac Lab rebuilds the matrix from the cfg list on every access and the actuators index with Python
        # lists, and each of those is a host-to-device copy, which a captured graph cannot repeat.
        self._allocation_matrix = torch.tensor(self.cfg.allocation_matrix, device=self.device, dtype=torch.float32)
        for actuator in self.actuators.values():
            # Thruster documents thruster_indices as slice | Tensor, and the property has no setter.
            if not hasattr(actuator, "_thruster_indices"):
                raise AttributeError(f"{type(actuator).__name__} has no _thruster_indices; "
                                     "Isaac Lab changed, so update GraphedMultirotor")
            if not isinstance(actuator._thruster_indices, slice):
                actuator._thruster_indices = torch.as_tensor(actuator._thruster_indices, dtype=torch.long,
                                                             device=self.device)
        # Initialization runs again whenever the simulation restarts and reallocates every buffer.
        self._actuator_graph = None

    @property
    def allocation_matrix(self) -> torch.Tensor:
        """One shared tensor, unlike the parent's fresh copy per access, so it must not be modified."""
        return self._allocation_matrix

    def write_data_to_sim(self):
        if not (self.use_cuda_graph and torch.device(self.device).type == "cuda"):
            super().write_data_to_sim()
            return
        with torch.cuda.device(self.device):
            if self._actuator_graph is None:
                self._capture_thrust_step()
            self._actuator_graph.replay()
        self._submit_wrench()

    def _thrust_step(self):
        self._apply_actuator_model()
        self._combine_thrusts()

    def _capture_thrust_step(self):
        # Warm-up on a side stream runs every kernel once outside capture, as PyTorch's CUDA graph guide
        # recommends. It advances the motor state, so that is copied back in place. actuator.reset would
        # instead resample the motor parameters and draw from the RNG.
        saved = {name: a.curr_thrust.clone() for name, a in self.actuators.items() if isinstance(a, Thruster)}
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._thrust_step()
        torch.cuda.current_stream().wait_stream(side)
        for name, thrust in saved.items():
            self.actuators[name].curr_thrust.copy_(thrust)
        graph = torch.cuda.CUDAGraph()
        # thread_local, since PhysX and Kit make CUDA calls from their own threads during capture.
        with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
            self._thrust_step()
        self._actuator_graph = graph

    def _submit_wrench(self):
        """The PhysX call of Multirotor._apply_combined_wrench, without its _combine_thrusts, which the graph ran."""
        self.root_physx_view.apply_forces_and_torques_at_position(
            force_data=self._internal_force_target_sim.view(-1, 3),
            torque_data=self._internal_torque_target_sim.view(-1, 3),
            position_data=None,
            indices=self._ALL_INDICES,
            is_global=False,
        )
