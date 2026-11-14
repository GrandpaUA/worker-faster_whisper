# RunPod Deploy Runbook

Ціль deploy process: endpoint має явно показувати, який саме image запущений.
`latest` може існувати для ручного тесту, але не має бути production deploy
target.

## Поточні images

| Worker | Docker image | GitHub workflow |
| --- | --- | --- |
| `whisper_asr` | `drgrandpa/whisper-worker` | `.github/workflows/build-workers.yml` |
| `separate_audio` | `drgrandpa/separate-worker` | `.github/workflows/build-workers.yml` |
| `styletts2_ua` | `drgrandpa/styletts2-ua` | `.github/workflows/build-workers.yml` |
| `holos_ua` | `drgrandpa/holos-ua` | `.github/workflows/build-workers.yml` |

## Правило image tags

Обов'язковий tag для deploy:

```text
drgrandpa/<image>:sha-<short_commit_sha>
```

Допустимий convenience tag:

```text
drgrandpa/<image>:latest
```

`latest` не використовувати для оновлення endpoint. Причина проста: mutable tag
не гарантує, що RunPod worker підтягне саме новий image. У нас уже був інцидент,
коли rebuild відбувся, але endpoint продовжив відповідати старим handler'ом.

## Build workflow

Поточний build workflow: `.github/workflows/build-workers.yml`.

Manual inputs:

- `worker`: `all`, `whisper_asr`, `separate_audio`, `styletts2_ua` або `holos_ua`;
- `nocache`: build без cached layers;
- `whisper_models`: comma-separated список моделей для prefetch у
  `drgrandpa/whisper-worker`; default `large-v2`.

На `push` у `main` workflow збирає matrix з трьох worker'ів для релевантних
шляхів і пушить `sha-*`, `latest` та tag ref для `v*` tags.

## Безпечний ручний deploy

1. Переконатись, що потрібний commit запушений у `worker-faster_whisper`.
2. Дочекатись успішного GitHub Actions build.
3. Взяти `sha-*` image tag з build summary або Docker Hub.
4. Для нового endpoint створити RunPod template/endpoint саме на цей image tag
   через `tools/runpod_endpoint.py create`. Для існуючого endpoint вручну
   оновити template/image у RunPod console або додати окрему `update`-команду
   перед автоматизацією production update.
5. Перевірити endpoint через реальний RunPod `/run` + `/status`, не тільки
   через UI status.
6. Перевірити, що output містить продукт: transcription segments, stems або WAV.

## Deploy/test tool

Tool живе в цьому repo, бо він керує worker image і RunPod endpoint'ами.
Поточна автоматизація покриває створення нового template+endpoint і smoke-test:

```bash
python tools/runpod_endpoint.py gpus
python tools/runpod_endpoint.py create --worker styletts2_ua --image drgrandpa/styletts2-ua:sha-e706b9e
python tools/runpod_endpoint.py create --worker whisper_asr --image drgrandpa/whisper-worker:sha-e706b9e
python tools/runpod_endpoint.py create --worker separate_audio --image drgrandpa/separate-worker:sha-e706b9e
python tools/runpod_endpoint.py info <endpoint_id>
python tools/runpod_endpoint.py run-styletts2 <endpoint_id> --out styletts2_test.wav
```

`RUNPOD_API_KEY` читається з environment, `--env <path>` або `.env`. При запуску
з цього repo tool також перевіряє sibling checkout `../subtitres/.env`.

`create` відкидає `latest`, untagged image і tag'и не виду `sha-*`. Це навмисно:
production endpoint має бути прив'язаний до конкретного build artifact.

`info` читає endpoint через RunPod management REST API v2
`GET https://api.runpod.io/v2/serverless/{id}`. Старий прямий GraphQL
`endpoint(id: ...)` більше не використовувати: актуальний GraphQL шлях для
списку endpoint'ів іде через `myself { endpoints { ... } }`, а REST v2 одразу
повертає endpoint з image, workers, gpu і scaling.

## Whisper model prefetch

Звичайний build `drgrandpa/whisper-worker` prefetch'ить `large-v2`, бо це
production default основного застосунку. Для експериментального image можна
передати Docker build arg:

```text
WHISPER_MODELS=small,large-v2
```

Не додавати кілька Whisper моделей без причини: кожна модель збільшує image на
гігабайти і подовжує build/pull.

## Що вважати успішним deploy

Для `whisper_asr`:

- endpoint приймає `audio` або `audio_base64`;
- `model` у output відповідає запитаній моделі;
- `device` показує `cuda`, якщо endpoint має GPU;
- `segments` непорожній для тестового аудіо з мовою;
- `task: "separate"` повертає явну помилку, бо це не той endpoint.

Для `separate_audio`:

- endpoint приймає тільки `task: "separate"`;
- `engine: "demucs"` і `engine: "roformer"` повертають stems або metadata;
- для `return_stems=false` повертаються розміри stem'ів;
- `cuda_available`, `gpu_name` і для Roformer `torch_device`/`onnx_execution_provider`
  дозволяють перевірити, що job реально пішов на GPU.

Для `styletts2_ua` і `holos_ua` (однаковий контракт):

- endpoint повертає `audio_base64`;
- WAV mono, 16-bit PCM, 22050 Hz;
- `duration_sec > 0`;
- batch mode повертає `parts`;
- `parts` монотонні і не виходять за межі WAV duration.

## Secrets

Потрібні GitHub repository secrets для build workflows:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

`RUNPOD_API_KEY` не потрібен для build. Його додавати в GitHub secrets тільки
якщо ми свідомо робимо CI-driven deploy. Для поточного безпечного етапу deploy
має бути ручним або через локальний tool, який читає `.env`.

## Endpoint settings

Для першої стабілізації не міняти одночасно image і endpoint resources. Якщо
міняємо image - не міняємо GPU pool, disk, workers, timeout. Якщо міняємо
resources - не міняємо image. Так легше зрозуміти причину регресу.

Network volumes:

- можуть зменшити download/cache час;
- прив'язують worker до датацентру;
- можуть зменшити доступність GPU;
- не синхронізуються автоматично між датацентрами.

Тому network volume - окремий експеримент після image-level prefetch і вимірів
cold start.

FlashBoot:

- може зменшити cold start;
- не замінює model prefetch;
- не доводить, що endpoint працює правильним image.

Тому FlashBoot - endpoint optimization, а не заміна відтворюваного deploy.

## Rollback

Rollback - це не rebuild. Rollback має оновити endpoint на попередній відомий
добрий `sha-*` image tag.

Перед rollback треба зберегти:

- endpoint id;
- bad image tag;
- previous good image tag;
- RunPod job id, який показав регрес;
- короткий симптом.

## Джерела

- RunPod deploy workers: https://docs.runpod.io/serverless/workers/deploy
- RunPod manage endpoints: https://docs.runpod.io/sdks/graphql/manage-endpoints
- RunPod send requests: https://docs.runpod.io/serverless/endpoints/send-requests
- Docker metadata action: https://github.com/docker/metadata-action
- Docker cache with GitHub Actions: https://docs.docker.com/build/ci/github-actions/cache/
- GitHub Actions secure use: https://docs.github.com/en/actions/reference/security/secure-use
