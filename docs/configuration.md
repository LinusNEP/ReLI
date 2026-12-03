# Configuration

We configure ReLI with a single YAML file in which every option is typed, and unknown keys are rejected. The resolved configuration:

```bash
reli config -c sim
```

(bundled-examples)=
## Bundled examples

We bundle the following examples, which `-c` accepts by name as well as file paths:

| Name | Setup |
|---|---|
| `sim` | Simulated wheeled robot with the office destinations and objects |
| `webcam_local` | `sim` with a webcam, SAM 3 and monocular depth |
| `romr_ros1` | ROMR on ROS 1 Noetic with move_base, through rosbridge |
| `ros2_nav2` | ROS 2 robot with Nav2 and an RGB-D camera |

```yaml
extends: romr_ros1                 # bundled name
robot:
  rosbridge: {host: 10.0.0.42}
```

## Language model

```yaml
llm:
  provider: openai                 # openai | openai_compatible | anthropic | gemini
  model: gpt-5.4-mini
  base_url: null                   # required for openai_compatible
  structured_output: auto          # auto | schema | json | prompt
  attach_image: false              # send the camera frame to a vision-language model
```

## Destinations

The model chooses configured destination keys:

```yaml
destinations:
  kitchen: {name: Kitchen, aliases: [canteen], x: 5.31, y: -13.08, yaw_deg: 90}
```

## Prompts

Prompt and robot messages are in
[`src/reli/resources/prompts.yaml`](https://github.com/LinusNEP/ReLI/blob/main/src/reli/resources/prompts.yaml).
`prompts_file:` points to a YAML file.

## Reference

```{include} _generated/config_reference.md
```
