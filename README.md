# biggerbluebutton_translator

This demo container runs a simple translation worker using the NLLB-200 model.

## Usage

Build the image and start the worker.  The compose file mounts the entire
repository into the container so edits on the host are immediately visible.
The container now runs `worker.py`, which consumes translation tasks from a
RabbitMQ queue called `translation_task`:

```bash
docker compose build
docker compose run worker
```

The worker listens on RabbitMQ for JSON messages with the keys
`content`, `target_language`, `meetingID`, `type` and `reply_to`.  An optional
`src_lang` field can be supplied to specify the source language.  When provided
the worker skips language detection and uses this code directly. The tokenizer
is configured with this language so translations remain accurate.
The `target_language` can now be given as a common ISO language code such as
`en` or `ar`.  It will be mapped internally to the NLLB language tag required by
the model.  If the code does not match any known language, translation defaults
to English. If the detected or provided source language matches the target
language, translation is skipped and the original text is returned unchanged.
After translation the result is published to the queue named by `reply_to`.

The translation process logs to `logs/translate.log` inside the repository.
The NLLB model is loaded once at container startup and kept in VRAM so each
task only performs the translation step.  The entire input text is translated in
one pass, with its language detected at runtime using `langdetect` when
`src_lang` is not provided. `langdetect` is lightweight and works well for short
snippets. For better accuracy on large or mixed-language text, consider
integrating `fasttext`, which is more robust but requires a larger model file.
The `accelerate` package is required when using `device_map="auto"` for
memory-efficient loading.

