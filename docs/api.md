# API Reference

Main entry points of our API: {py:func}`reli.build_system` and {py:class}`reli.ReLIAgent`. The remaining modules can also be used on their own, for example the action catalogue to validate plans, or the geometry functions in perception experiments.

## System and agent

```{eval-rst}
.. autofunction:: reli.runtime.build_system

.. autoclass:: reli.runtime.System
   :members: close

.. autoclass:: reli.agent.ReLIAgent
   :members: handle, emergency_stop, awaiting_consent, close

.. autoclass:: reli.agent.TurnResult

.. autoclass:: reli.types.Event

.. autoclass:: reli.types.Pose2D
   :members:

.. autoclass:: reli.types.Action
   :members: get, to_dict
```

## Configuration

```{eval-rst}
.. autoclass:: reli.config.ReLIConfig
   :members: load, resolve
   :exclude-members: model_config
```

The full list of options is in {doc}`configuration`.

## Planning (language to action)

```{eval-rst}
.. automodule:: reli.planner
   :no-members:

.. autoclass:: reli.planner.Planner
   :members: plan, system_prompt

.. autoclass:: reli.planner.PlanningContext

.. autoclass:: reli.planner.Plan
   :members: usable
```

## Actions

```{eval-rst}
.. automodule:: reli.actions
   :no-members:

.. autoclass:: reli.actions.Catalog
   :members: validate, turn_schema, describe

.. autofunction:: reli.actions.expand

.. autofunction:: reli.actions.is_motion
```

## Safety and consent

```{eval-rst}
.. autoclass:: reli.safety.SafetyGuard
   :members: review, goal_allowed

.. autoclass:: reli.safety.SafetyReport
   :members: ok

.. automodule:: reli.consent
   :no-members:

.. autoclass:: reli.consent.ConsentClassifier
   :members: classify
```

## Execution and robots

```{eval-rst}
.. autoclass:: reli.executor.Executor
   :members: submit, run, cancel_motion, emergency_stop, busy

.. autoclass:: reli.executor.Reporter
   :members:

.. autoclass:: reli.robot.base.Robot
   :members: pose, odometry, move, turn, arc, face, wait, navigate_to, stop, close

.. autoclass:: reli.robot.base.MotionResult

.. autoclass:: reli.robot.sim.SimRobot

.. automodule:: reli.robot.rosbridge
   :no-members:

.. autoclass:: reli.robot.rosbridge.RosbridgeRobot

.. autoclass:: reli.robot.rosbridge.RosbridgeCamera

.. autoclass:: reli.robot.rosbridge.RosbridgeIO
   :members: say, image
```

## Perception

```{eval-rst}
.. automodule:: reli.perception.grounder
   :no-members:

.. autoclass:: reli.perception.base.Grounder
   :members: observe, locate, remembered, frame

.. autoclass:: reli.perception.base.GroundedObject

.. autoclass:: reli.perception.grounder.VisionGrounder

.. autoclass:: reli.perception.grounder.SimGrounder

.. autofunction:: reli.perception.detectors.build_detector

.. automodule:: reli.perception.verifier
   :no-members:

.. autofunction:: reli.perception.verifier.select_scores

.. autofunction:: reli.perception.verifier.energy

.. automodule:: reli.perception.geometry
   :members: mask_quality, degradation_vector, degradation_weight, region_depth,
             backproject, base_from_optical, base_to_map

.. autoclass:: reli.perception.tracking.SceneMemory
   :members: update, query, describe
```

## Language models

```{eval-rst}
.. autofunction:: reli.llm.build_provider

.. autoclass:: reli.llm.LLMProvider
   :members: complete

.. autoclass:: reli.llm.ChatMessage

.. autoclass:: reli.localization.Localizer
   :members: message
```

## Evaluation

```{eval-rst}
.. automodule:: reli.evaluation
   :no-members:

.. autofunction:: reli.evaluation.evaluate

.. autofunction:: reli.evaluation.plans_match

.. autofunction:: reli.evaluation.task_success

.. autofunction:: reli.evaluation.summarise
```
