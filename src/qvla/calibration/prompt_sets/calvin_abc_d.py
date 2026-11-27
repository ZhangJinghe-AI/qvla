"""CALVIN ABC-D task prompts for synthetic calibration.

Enumerated from unique ``task_descriptions`` in
``pi05_calvin_rollout_ns120_s7_c5_j2_e10_v2.npz`` (32 prompts).
"""

from __future__ import annotations

PROMPTS: tuple[str, ...] = (
    "take the red block and rotate it to the left",
    "grasp and lift the pink block",
    "push the sliding door to the right side",
    "grasp and lift the red block",
    "take the red block and rotate it to the right",
    "go push the pink block right",
    "go push the red block right",
    "stack the grasped block",
    "Take the pink block from the drawer",
    "press the button to turn off the led light",
    "grasp and lift the blue block",
    "press the button to turn on the led light",
    "store the grasped block in the drawer",
    "store the grasped block in the sliding cabinet",
    "slide the block that it falls into the drawer",
    "lift the red block from the sliding cabinet",
    "take the blue block and rotate it to the left",
    "take the pink block and rotate it to the right",
    "go push the red block left",
    "pull the handle to open the drawer",
    "take the blue block and rotate it to the right",
    "push the sliding door to the left side",
    "lift the blue block from the sliding cabinet",
    "go push the blue block right",
    "push the handle to close the drawer",
    "go push the blue block left",
    "Take the red block from the drawer",
    "use the switch to turn on the light bulb",
    "lift the pink block from the sliding cabinet",
    "go push the pink block left",
    "use the switch to turn off the light bulb",
    "remove the stacked block",
)
