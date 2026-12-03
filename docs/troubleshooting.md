# Troubleshooting

**`Invalid configuration in ...: Extra inputs are not permitted`**
: A key is misspelt or in the wrong section. Run `reli config -c my_robot.yaml` to see the valid structure, or check {doc}`configuration`.

**`LLM call failed` / `service unavailable`**
: Check the API key variable of the configured provider (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`), `llm.model`, and for `openai_compatible` that `llm.base_url` ends in `/v1` and the server is running. Rate-limit and server errors are retried automatically (`llm.retries`).

**The robot keeps asking me to rephrase**
: The model's output failed validation even after self-repair. Run with `logging: {level: DEBUG}` or look at `raw` and `errors` in `runs/interactions-*.jsonl`.
  Small local models sometimes cannot follow the schema. Try a larger model, or `llm.structured_output: schema` if the server supports constrained decoding (vLLM, llama.cpp and Ollama do).

**Replies come back in the wrong language**
: Very short replies such as "ok" keep the conversation's language. Set `language.fixed`, choose the language in the web interface, or pass `reli chat --language xx` to skip detection.

**`perception.detector 'sam3' needs: pip install 'reli-robot[vision]'`**
: Install the vision extra. For SAM 3, also accept the licence of `facebook/sam3` on Hugging Face and run `hf auth login`.

**CUDA out of memory**
: Use a lighter detector (`owlv2` or `yolo_world`), turn off the verifier, use a smaller depth model, or set `perception.device: cpu` for some of them.

**Objects are found but positions are wrong**
: Check `camera.extrinsics` (mount height and pitch) and make sure the depth image is aligned to the colour image. A constant left/right offset usually means a wrong `yaw_deg`.

**"I could not find a ... around me"**
: The detector found nothing above `perception.score_threshold`. Lower the threshold, name the object differently, or enable `perception.search` so the robot looks around.

**`No odometry received from the robot` / navigation does nothing**
: Check that rosbridge is running and reachable (`robot.rosbridge.host`, port 9090), that the topic names in `robot.rosbridge.topics` exist (`rostopic list` or `ros2 topic list`), and that `ros_version` is correct. If the navigation action is missing, ReLI logs a warning and uses its built-in point controller, which has no obstacle avoidance.

**ROS 2 robot ignores velocity commands**
: Recent `diff_drive_controller` versions expect `geometry_msgs/TwistStamped`: set `robot.rosbridge.cmd_vel_stamped: true`.

**The plan is rejected for safety reasons**
: The message names the step and the limit. Adjust `safety` (limits, `workspace`) if the limit is too strict for the environment, or use `on_violation: clamp`.

**The web page shows no camera**
: The camera card only appears when a camera is configured and has delivered a frame.
  The simulated perception (`detector: sim`) has no images.

**Microphone button does nothing**
: Browser speech recognition is not available in every browser (Firefox, for example). Set `speech.backend: faster_whisper` or `openai` to recognise speech on the server. Microphone access also requires `localhost` or HTTPS.
