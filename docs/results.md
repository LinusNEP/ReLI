# Results and Citation

We summarise the results reported in our paper ([arXiv:2505.01862](https://arxiv.org/abs/2505.01862)), obtained with GPT-4o. {doc}`evaluation` describes how to run the same instruction set with any model.

## Evaluation setup

We evaluated ReLI on **140 languages** from the ISO 639 catalogue, spanning Indo-European, Afro-Asiatic, Austro-Asiatic, Sino-Tibetan, Niger-Congo and other families. We grouped the languages into three tiers: **high-resource** (HRL), **low-resource** (LRL), and **vulnerable** (VUL), which covers creoles, vernaculars and endangered languages.

Each language received 130 balanced trials across five task categories, for more than **70,000 multi-turn interactions** in total. The task categories cover parsing, environment-based decisions, numeric reasoning, conditional branching and multimodal understanding. We ran all the experiments in a simulated multi-room office and in a real laboratory of about 28.7 × 12.8 m, on a wheeled differential-drive robot ([ROMR](https://github.com/LinusNEP/ROS-Mobile-Robot)) and a Unitree Go1 quadruped, both with RGB-D cameras and LiDAR. We compared GPT-4o, GPT-4o-mini and LLaMA 3.2, and report the results of GPT-4o.

```{raw} html
<div class="reli-grid">
```

:::{figure} media/language_diversity.*
:alt: Distribution of the 140 evaluated languages

Language diversity: the 140 evaluated languages
:::

:::{figure} media/task_diversity.*
:alt: Distribution of task instructions

Task diversity: distribution of the task instructions
:::

```{raw} html
</div>
```

## Same task, different languages

:::{figure} media/example_languages.*
:alt: The same navigation task in different languages
:width: 100%

Coordinates and passageways, instructed in different languages
:::

```{raw} html
<div class="reli-grid">
```

:::{figure} media/example_german.*
:alt: German instruction

German
:::

:::{figure} media/example_turkish.*
:alt: Turkish instruction

Turkish
:::

:::{figure} media/example_maori.*
:alt: Māori instruction

Māori
:::

:::{figure} media/example_tok_pisin.*
:alt: Tok Pisin instruction

Tok Pisin
:::

```{raw} html
</div>
```

## Task success across languages

:::{figure} media/success_rate.*
:alt: Task execution success rate across languages and tasks
:width: 100%

Task execution success rate across languages and task instructions (top), and short-versus long-horizon performance (bottom)
:::

### High-resource languages

We obtained instruction parsing accuracy of about 97–99 %, with average response times of about 2.10–2.20 s (English: 99.6 % IPA). Arabic and Chinese are slightly lower, which we attribute to input difficulties rather than to the model.

```{raw} html
<div class="reli-grid">
```

:::{figure} media/hrl_performance.*
:alt: Performance on high-resource languages

High-resource languages
:::

:::{figure} media/example_hrl.*
:alt: High-resource language example

Example: tracing a 2 m circle
:::

:::{figure} media/hrl_task_station.*
:alt: Navigate to the brick station and stay for 10 seconds

Example: go to the brick station and stay for 10 s
:::

```{raw} html
</div>
```

### Low-resource languages

Overall success is 92–98 %, with response times of 2.12–2.76 s. Irish, Sicilian, Shona, Yoruba and Javanese exceed 96 %, while Serbian, Tibetan, Burmese and Fijian stay below 95 %.

```{raw} html
<div class="reli-grid">
```

:::{figure} media/example_lrl.*
:alt: Low-resource language example

Example instruction in a low-resource language
:::

:::{figure} media/lrl_task_station.*
:alt: Go to the brick station while avoiding obstacles

Example: reach the brick station, avoiding obstacles
:::

:::{figure} media/lrl_task_forward.*
:alt: Move forward 6000 mm

Example: move forward 6000 mm (unit conversion)
:::

```{raw} html
</div>
```

### Vulnerable languages

The average over creoles, vernaculars and endangered languages is above 94 %. Nigerian Pidgin, Tok Pisin and Haitian Creole come close to high-resource performance, whereas Breton, Tiv, Cherokee, Acholi and Aramaic score lower, with response times above 2.4 s.

```{raw} html
<div class="reli-grid">
```

:::{figure} media/vul_performance_1.*
:alt: Performance on vulnerable languages

Vulnerable languages
:::

:::{figure} media/example_vul.*
:alt: Vulnerable language example

Example instruction in a vulnerable language
:::

```{raw} html
</div>
```

In our user study, external participants rated the interaction's comfort and responsiveness favourably in more than 85 % of the answers.

## Videos

Spoken instructions in French, German, Chinese, Italian, English and Arabic, and in several languages with conditional spatial reasoning.

```{include} _generated/videos.md
```

## Data and reproduction

The folder [`benchmark/`](https://github.com/LinusNEP/ReLI/tree/main/benchmark) contains the test instructions, the GPT and NLLB translations with their quality metrics, the reference plans and the scripts that produce them. The instructions are bundled as the `paper` benchmark ({doc}`evaluation`).

## Citation

If our work is useful in your research, please cite:

```bibtex
@article{nwankwo2025reli,
  title   = {ReLI: Cross-Lingual Language-to-Action Grounding for Human-Robot Interaction},
  author  = {Nwankwo, Linus and Ellensohn, Bjoern and {\"O}zdenizci, Ozan and Rueckert, Elmar},
  journal = {arXiv preprint arXiv:2505.01862},
  year    = {2025}
}
```

All figures and videos on this site are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code is released under the [MIT licence](https://github.com/LinusNEP/ReLI/blob/main/LICENSE).
