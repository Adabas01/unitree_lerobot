"""Dex1 state must remain available when arm setup outlasts DDS discovery."""

import argparse
import threading
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unitree_lerobot.eval_robot import make_robot
from unitree_lerobot.eval_robot.robot_control import robot_hand_unitree as hand


class Dex1StartupTest(unittest.TestCase):
    def test_state_survives_delayed_arm_setup(self):
        for sim in (False, True):
            with self.subTest(sim=sim), ExitStack() as stack:
                arm_started = False
                stop = threading.Event()
                subscribers = []

                class Subscriber:
                    def __init__(self, topic, message_type):
                        self.q = 1.25 if "/left/" in topic else 2.5
                        subscribers.append(self)

                    def Init(self):
                        # Reproduce the observed failure: late readers discover the
                        # topic but receive no data, even if the timeout is extended.
                        self.receiving = not arm_started

                    def Read(self):
                        if stop.wait(0.001):
                            raise SystemExit
                        if self.receiving:
                            return SimpleNamespace(states=[SimpleNamespace(q=self.q)])
                        return None

                class ArmIK:
                    def __init__(self):
                        nonlocal arm_started
                        arm_started = True

                factory = stack.enter_context(patch.object(make_robot, "ChannelFactoryInitialize"))
                stack.enter_context(patch.object(hand, "ChannelFactoryInitialize"))
                stack.enter_context(patch.object(hand, "ChannelSubscriber", Subscriber))
                publishers = stack.enter_context(patch.object(hand, "ChannelPublisher"))
                stack.enter_context(patch.object(make_robot, "ChannelPublisher"))
                stack.enter_context(patch.object(hand.Dex1_1_Gripper_Controller, "control_thread", Mock()))
                stack.enter_context(patch.dict(make_robot.ARM_CONFIG, {
                    "G1_29": {"controller": lambda: object(), "ik_solver": ArmIK, "dof": 14},
                }))
                interface = None
                try:
                    interface = make_robot.setup_robot_interface(argparse.Namespace(
                        arm="G1_29", ee="dex1", sim=sim, motion=False,
                        network_interface="lo" if sim else "test-ethernet", dds_timeout=0.1,
                        sim_helpers=False, base_type="legs",
                    ))
                    mem = interface["ee_shared_mem"]
                    self.assertEqual((mem["left"].value, mem["right"].value), (1.25, 2.5))
                    self.assertEqual(len(subscribers), 2)
                    factory.assert_called_once_with(1 if sim else 0, "lo" if sim else "test-ethernet")
                    publishers.return_value.Write.assert_not_called()
                finally:
                    stop.set()
                    if interface is not None:
                        interface["ee_ctrl"].subscribe_state_thread.join(timeout=1)


if __name__ == "__main__":
    unittest.main()
