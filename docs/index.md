# ReLI Documentation

```{raw} html
<p class="reli-badges">
  <a href="https://pypi.org/project/reli-robot/"><img alt="PyPI" src="https://img.shields.io/pypi/v/reli-robot.svg"></a>
  <a href="https://pypi.org/project/reli-robot/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/reli-robot.svg"></a>
  <a href="https://arxiv.org/abs/2505.01862"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2505.01862-b31b1b.svg"></a>
  <a href="https://github.com/LinusNEP/ReLI/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/LinusNEP/ReLI/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/LinusNEP/ReLI/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>
```

```bash
pip install reli-robot
```

## Regardless of the Language of task Instructions

We present ReLI, a framework that enables humans to interact with a mobile robot **in their own language**, written or spoken, and turns their intents into safe robot actions. A ReLI robot can answer questions, navigates to named destinations and coordinates, finds and approaches objects it sees, traces shapes, reports what is around it, etc., all in the user's language.

To this end, we ground large pre-trained foundation models as language-to-action models that provide common-sense reasoning and high-level robot control through free-form conversation.

```{raw} html
<div class="reli-stats">
  <div><b>140</b><span>languages evaluated</span></div>
  <div><b>70K+</b><span>multi-turn interactions</span></div>
  <div><b>≈ 90–99 %</b><span>parsing accuracy and task success</span></div>
  <div><b>≈ 2.1–2.8 s</b><span>average response time</span></div>
</div>
```

We benchmarked ReLI across high-resource, low-resource and vulnerable languages (including creoles and endangered languages), on a wheeled robot and a quadruped, both in simulation and in the real world. See {doc}`results`.

:::{figure} media/hero.*
:alt: ReLI overview
:width: 100%

ReLI maps free-form instructions in any language into robot actions.
:::

```{raw} html
<div class="reli-grid">
```

:::{figure} media/example_french.*
:alt: French instruction example

French
:::

:::{figure} media/example_mixed.*
:alt: Mixed-language instruction example

Several languages in one instruction
:::

```{raw} html
</div>
```

:::{admonition} Try it without a robot
:class: tip

Our simulator runs on any laptop. The first command needs no language model: it validates, expands, safety-checks and executes the plan.

```bash
pip install "reli-robot[web]"
reli simulate -c sim '[{"action": "POLYGON", "sides": 4, "side_length": 1.5}]'
reli chat     -c sim   # talk in any language (needs an LLM API key or Ollama)
reli web      -c sim   # browser interface with speech, map and camera
```

`sim` is one of the bundled example configurations; see {doc}`configuration`.
:::

# Useful Links

- Source code: [github.com/LinusNEP/ReLI](https://github.com/LinusNEP/ReLI)
- Python package: [pypi.org/project/reli-robot](https://pypi.org/project/reli-robot/)
- Paper: [arXiv:2505.01862](https://arxiv.org/abs/2505.01862)
- Project page: [sites.google.com/view/relimultlingual](https://sites.google.com/view/relimultlingual/overview)
- Robot used in the experiments: [ROMR (ROS-Mobile-Robot)](https://github.com/LinusNEP/ROS-Mobile-Robot)
- Related work: [TCC-IRoNL](https://linusnep.github.io/TCC-IRoNL/)
- Issues and questions: [GitHub issues](https://github.com/LinusNEP/ReLI/issues)

```{toctree}
:hidden:
:caption: Getting Started

getting_started
toolkit
```

```{toctree}
:hidden:
:caption: Using ReLI

architecture
configuration
perception
robots
evaluation
troubleshooting
```

```{toctree}
:hidden:
:caption: About

results
api
changelog
```
