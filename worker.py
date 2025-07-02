import pika
import json
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import logging
import os
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    filename='translation.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logging.info("Worker started. Loading NLLB model.")

model_name = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cuda")

logging.info("Model loaded successfully.")

def chunk_text(text, max_chunk=400):
    sentences = text.split('. ')
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) < max_chunk:
            current += sentence + ". "
        else:
            chunks.append(current)
            current = sentence + ". "
    if current:
        chunks.append(current)
    return chunks

def translate_script(script, target_lang):
    chunks = chunk_text(script)
    translations = []
    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.lang_code_to_id[target_lang],
            max_length=512
        )
        translation = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        translations.append(translation)
    return ' '.join(translations)

def get_rabbitmq_connection():
    credentials = pika.PlainCredentials(
        os.getenv('RABBITMQ_USER'),
        os.getenv('RABBITMQ_PASSWORD')
    )
    parameters = pika.ConnectionParameters(
        host=os.getenv('RABBITMQ_HOST'),
        port=int(os.getenv('RABBITMQ_PORT')),
        virtual_host=os.getenv('RABBITMQ_VHOST'),
        credentials=credentials
    )
    return pika.BlockingConnection(parameters)

def callback(ch, method, properties, body):
    payload = json.loads(body)
    task_id = payload['task_id']
    request_id = payload['id']

    logging.info(f"Received task: {task_id}, Request ID: {request_id}")

    translated_content = translate_script(payload['script'], payload['translation_language'])

    result_payload = {
        'task_id': task_id,
        'id': request_id,
        'translated_content': translated_content
    }

    connection = get_rabbitmq_connection()
    channel = connection.channel()
    channel.queue_declare(queue='translation_result', durable=True)
    channel.basic_publish(
        exchange='',
        routing_key='translation_result',
        body=json.dumps(result_payload),
        properties=pika.BasicProperties(delivery_mode=2)
    )
    connection.close()

    logging.info(f"Completed task: {task_id}, published result.")
    ch.basic_ack(delivery_tag=method.delivery_tag)

def declare_queue(conn, chan, queue_name):
    try:
        chan.queue_declare(queue=queue_name, passive=True)
        logging.info(f"Queue '{queue_name}' already exists.")
        return chan                                    # still open
    except pika.exceptions.ChannelClosedByBroker:
        # old channel is dead; open a new one
        new_chan = conn.channel()
        new_chan.queue_declare(queue=queue_name, durable=True)
        logging.info(f"Queue '{queue_name}' created.")
        return new_chan                                # return the *new* channel


connection = get_rabbitmq_connection()
channel    = connection.channel()

channel = declare_queue(connection, channel, 'translation_request')
channel = declare_queue(connection, channel, 'translation_result')

channel.basic_qos(prefetch_count=1)
channel.basic_consume(queue='translation_request', on_message_callback=callback)
channel.start_consuming()
