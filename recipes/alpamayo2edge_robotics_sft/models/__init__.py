# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training extension of the Alpamayo 2 Edge for Robotics inference model."""

__all__ = ["TrainableAlpamayo2EdgeRobotics"]


def __getattr__(name):
    if name == "TrainableAlpamayo2EdgeRobotics":
        from alpamayo2edge_robotics_sft.models.trainable import TrainableAlpamayo2EdgeRobotics

        return TrainableAlpamayo2EdgeRobotics
    raise AttributeError(name)
