# biggerbluebutton_translator

This demo container runs a simple translation worker using the NLLB-200 model.

## Usage

Build the image and start the worker.  The compose file mounts the entire
repository into the container so edits on the host are immediately visible:

```bash
docker compose build
docker compose run worker
```

By default the worker translates a small Arabic sample to English.  You can
provide a path to a text file to translate instead:

```bash
docker compose run worker translator.py /path/to/file.txt
```

The translation process logs to `logs/translate.log` inside the repository.
The model loads in half precision with `device_map="auto"` to reduce GPU memory
usage. The entire input text is translated in one pass, with its language
detected at runtime using `langdetect`. `langdetect` is lightweight and works
well for short snippets. For better accuracy on large or mixed-language text,
consider integrating `fasttext`, which is more robust but requires a larger
model file. The `accelerate` package is required when using
`device_map="auto"` for memory-efficient loading.

