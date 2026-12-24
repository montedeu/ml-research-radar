# Правила разметки

По этим правилам модель извлекает сущности, а разработчик размечает эталон (#9). Определения — в `GLOSSARY.md`, причины — в ADR 0001, 0002 и 0005. Промпт (`EXTRACTION_PROMPT` в `extraction.py`) говорит модели то же самое по-английски.

Составлены агентом 24 декабря 2026 по пилотному набору. В тот же день разработчик поручил агенту выбрать стоп-список, который по ADR 0005 выбирает он сам.

## Что размечать

1. Каждую сущность, названную в названии или аннотации, независимо от роли: предложена, использована, взята для сравнения, отвергнута.
2. Только то, что написано. Подразумеваемое и более широкое семейство не добавляются.
3. Название, которое впервые вводит сама статья, — тоже сущность.
4. Описания без собственного имени («our framework», «a two-stage pipeline»), метрики, языки, организации и программные библиотеки — не сущности.

## Тип

| Тип | Правило |
|---|---|
| `model` | обученная модель или семейство с именем релиза, в том числе модель, которую вводит статья |
| `method` | техника, алгоритм, архитектура, процедура обучения или вывода; фреймворк, конвейер или агентная система с именем |
| `dataset` | датасет, корпус или бенчмарк с именем; бенчмарк — не задача |
| `task` | проблема, которую решают или на которой оценивают |

Если у сущности есть имя релиза и свои веса, это модель, а не метод. У одного имени в одной статье один тип.

## Граница имени

- Написание копируется из текста: регистр, дефисы, число.
- Уточнения языка, домена и размера отбрасываются: «Llama 3.1 8B» → «Llama 3.1». Другие части имени остаются: «Llama-3.1-Instruct».
- Число параметров («8B», «8x7B») у моделей отбрасывает и код при записи ответа (`without_size`).
- Версия остаётся: «Llama 3.1», а не «Llama».
- Если введена аббревиатура, размечаются и она (полная форма — в `expansion`), и полная форма отдельной строкой.

## Стоп-список

Закрытый перечень — `src/research_radar/data/stop_list.txt`. Промпт перечисляет его модели, а код отбрасывает эти понятия при записи ответа. Изменение списка означает новый полный прогон и повторный проход по эталону (ADR 0005).

| Группа | Почему |
|---|---|
| Классы моделей: LLM, VLM, MLLM, PLM, reasoning model и другие | по GLOSSARY модель — это имя релиза, а у класса его нет. В пилоте «LLM» и «large language model» стояли первыми, причём «large language model» попадала то в модели, то в задачи |
| Области: NLP, machine learning, deep learning, AI, neural network | называют область, а не то, что в ней сравнивают |
| Общие слова: reasoning, classification, evaluation, zero-shot, multimodal | подходят почти к любой статье; размечаются конкретные имена («mathematical reasoning», «sentiment classification») |

Частые понятия, которые в список не вошли, потому что им есть с чем сравниваться на том же уровне: reinforcement learning, supervised fine-tuning, chain-of-thought, in-context learning, Transformer, question answering.

## Разобранные примеры из пилотного набора

| Статья | В тексте | Разметка | Почему |
|---|---|---|---|
| 2511.09396 | «the Llama-3.1-Instruct model and a Basque-adapted variant called Latxa» | `model` Llama-3.1-Instruct; `model` Latxa | «Instruct» — не язык, не домен и не размер, поэтому остаётся |
| 2511.09396 | «Multimodal Large Language Models» | ничего | класс моделей, стоп-список |
| 2512.00496 | «a multimodal and multilingual architecture, CACARA, trained through emergent alignment learning» | `model` CACARA; `method` emergent alignment learning | обученная модель с именем и названный способ обучения |
| 2512.02251 | «(CAIRNS), a framework that enables experts…» | `method` CAIRNS | фреймворк, а не модель |
| 2511.11041 | «Massive Multilingual Text Embedding Benchmark (MMTEB)» | `dataset` MMTEB и `dataset` Massive Multilingual Text Embedding Benchmark | аббревиатура и полная форма — две строки, одна сущность после словаря |
| 2511.11362 | «Memory-efficient zeroth-order optimization (MeZO)» | `method` MeZO; `method` Memory-efficient zeroth-order optimization | более широкое «zeroth-order optimization» размечается, только если названо отдельно (здесь — в названии статьи) |
| 2511.21066 | «three datasets, such as Twitter Indonesia Sarcastic, SemEval-2018 Task 3, and MUStARD» | три `dataset` | «Task 3» — часть имени датасета |
| 2512.17267 | «travel planning, clinical note generation, or dialogue» | `task` travel planning; `task` clinical note generation; `task` dialogue | названные задачи, хотя они лишь пример |
| 2511.15005 | «Hallucination Dynamics in Large Language Models» | без машинного перевода | первый промпт приводил «machine translation» примером, и модель приписала его статье, где его нет |
| 2601.04696 | «BERT (Bidirectional Encoder Representations from Transformers)» | `model` BERT; `model` Bidirectional Encoder Representations from Transformers | обе формы одного типа |
