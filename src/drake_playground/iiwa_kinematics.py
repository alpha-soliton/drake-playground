"""Helper wrapping Drake's MultibodyPlant for the KUKA iiwa14 kinematics.

We keep only what is needed to compute forward kinematics (frame pose of the
end-effector) and the 6xN spatial geometric Jacobian with respect to
end-effector translation + angular velocity, expressed in the world frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import JacobianWrtVariable

IIWA_SDF_URL = (
    "package://drake_models/iiwa_description/sdf/iiwa14_no_collision.sdf"
)
END_EFFECTOR_BODY = "iiwa_link_7"
BASE_BODY = "iiwa_link_0"


@dataclass
class IiwaKinematics:
    """Minimal kinematics wrapper around a MultibodyPlant holding one iiwa14."""

    plant: MultibodyPlant
    plant_context: object  # Context
    ee_frame: object
    world_frame: object

    @classmethod
    def build(cls) -> "IiwaKinematics":
        plant = MultibodyPlant(time_step=0.0)
        parser = Parser(plant)
        parser.AddModelsFromUrl(IIWA_SDF_URL)
        plant.WeldFrames(
            plant.world_frame(),
            plant.GetFrameByName(BASE_BODY),
        )
        plant.Finalize()
        context = plant.CreateDefaultContext()
        return cls(
            plant=plant,
            plant_context=context,
            ee_frame=plant.GetFrameByName(END_EFFECTOR_BODY),
            world_frame=plant.world_frame(),
        )

    @property
    def num_positions(self) -> int:
        return self.plant.num_positions()

    def set_q(self, q: np.ndarray) -> None:
        self.plant.SetPositions(self.plant_context, q)

    def get_q(self) -> np.ndarray:
        return self.plant.GetPositions(self.plant_context).copy()

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (position p_W, rotation R_W) of the end-effector frame."""
        X = self.plant.CalcRelativeTransform(
            self.plant_context, self.world_frame, self.ee_frame
        )
        return X.translation().copy(), X.rotation().matrix().copy()

    def spatial_jacobian(self) -> np.ndarray:
        """6xN spatial geometric Jacobian J_W at the EE origin, expressed in W.

        Ordering: the top 3 rows correspond to angular velocity and the bottom
        3 rows to translational velocity of the EE origin (Drake's convention
        for CalcJacobianSpatialVelocity).
        """
        J = self.plant.CalcJacobianSpatialVelocity(
            self.plant_context,
            JacobianWrtVariable.kQDot,
            self.ee_frame,
            np.zeros(3),
            self.world_frame,
            self.world_frame,
        )
        return J

    def translational_jacobian(self) -> np.ndarray:
        """Lower 3 rows of the spatial Jacobian: maps qdot to EE linear velocity."""
        return self.spatial_jacobian()[3:, :]
