import json
import logging
import os
import pathlib
import pika
from dotenv import load_dotenv

LOG_DIR = pathlib.Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

from translator import translate_text

load_dotenv()

logging.basicConfig(
    filename=LOG_DIR / "translate.log",
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True,
)

logging.info("Worker started and waiting for tasks.")


def get_rabbitmq_connection():
    credentials = pika.PlainCredentials(
        os.getenv('RABBITMQ_USER'),
        os.getenv('RABBITMQ_PASSWORD')
    )
    parameters = pika.ConnectionParameters(
        host=os.getenv('RABBITMQ_HOST'),
        port=int(os.getenv('RABBITMQ_PORT')),
        virtual_host=os.getenv('RABBITMQ_VHOST'),
        credentials=credentials,
    )
    return pika.BlockingConnection(parameters)


def handle_task(ch, method, properties, body):
    payload = json.loads(body)
    content = payload.get('content')
    logging.info("Received content: %r (%s)", content, type(content).__name__)
    if not isinstance(content, str):
        logging.error("Invalid content type %s: %r", type(content).__name__, content)
        result = {
            'error': 'content must be a string',
            'type': payload.get('type'),
            'internalMeetingID': payload.get('internalMeetingID'),
        }
    else:
        try:
            translated = translate_text(
                content,
                payload['target_language'],
                src_lang=payload.get('src_language'),
            )
            if translated is None:
                result = {
                    'error': 'content must be a string',
                    'type': payload.get('type'),
                    'internalMeetingID': payload.get('internalMeetingID'),
                }
            else:
                logging.info("Result %s :", translated)
                result = {
                    'translated_content': translated,
                    'type': payload.get('type'),
                    'internalMeetingID': payload.get('internalMeetingID'),
                }
        except Exception as exc:
            logging.exception("Translation failed: %s", exc)
            result = {
                'error': str(exc),
                'type': payload.get('type'),
                'internalMeetingID': payload.get('internalMeetingID'),
            }

    connection = get_rabbitmq_connection()
    channel = connection.channel()
    reply_to = payload.get('reply_to')
    # channel.queue_declare(queue=reply_to, durable=True)
    channel.basic_publish(
        exchange='',
        routing_key=reply_to,
        body=json.dumps(result),
        properties=pika.BasicProperties(
                correlation_id=properties.correlation_id,
                content_type='application/json'
            )    
        )
    connection.close()

    ch.basic_ack(delivery_tag=method.delivery_tag)
    logging.info("Finished task for meeting %s", payload.get('internalMeetingID'))


def main():
    connection = get_rabbitmq_connection()
    channel = connection.channel()
    channel.queue_declare(queue='translation_tasks', durable=True)
    channel.basic_qos(prefetch_count=1)
    channel.basic_consume(queue='translation_tasks', on_message_callback=handle_task)
    channel.start_consuming()


if __name__ == '__main__':
    main()
