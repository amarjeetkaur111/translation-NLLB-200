import atexit
import json
import logging
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import pika
from dotenv import load_dotenv

LOG_DIR = pathlib.Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Importing this loads the model ONCE and logs the chosen GPU/dtype
from translator import translate_text, CUDA_DEVICE  # CUDA_DEVICE is exposed by translator.py

load_dotenv()

logging.basicConfig(
    filename=LOG_DIR / "translate.log",
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True,
)

logging.getLogger("pika").setLevel(logging.WARNING)
logging.info("Worker booting; translator bound to %s", CUDA_DEVICE)

QUEUE_IN   = os.getenv("TRANSLATION_QUEUE", "translation_tasks")
PREFETCH   = int(os.getenv("TRANSLATION_PREFETCH", "1"))
TRANSLATION_WORKERS = max(1, int(os.getenv("TRANSLATION_WORKERS", "1")))

EXECUTOR = ThreadPoolExecutor(max_workers=TRANSLATION_WORKERS)
atexit.register(EXECUTOR.shutdown, wait=True)

logging.info("Initialized translation executor with %d worker(s)", TRANSLATION_WORKERS)

def _get_conn_params() -> pika.ConnectionParameters:
    """Build reusable RabbitMQ connection parameters with heartbeats/timeouts."""
    credentials = pika.PlainCredentials(
        os.getenv('RABBITMQ_USER', 'guest'),
        os.getenv('RABBITMQ_PASSWORD', 'guest'),
    )
    return pika.ConnectionParameters(
        host=os.getenv('RABBITMQ_HOST', 'localhost'),
        port=int(os.getenv('RABBITMQ_PORT', '5672')),
        virtual_host=os.getenv('RABBITMQ_VHOST', '/'),
        credentials=credentials,
        # Heartbeat every 30s; pika I/O loop must stay responsive to keep it alive
        heartbeat=30,
        # If the broker applies connection blocking, give it up to 5 minutes then fail hard
        blocked_connection_timeout=300,
        client_properties={"connection_name": "translator_worker"},
    )

def _new_blocking_connection() -> pika.BlockingConnection:
    return pika.BlockingConnection(_get_conn_params())

def _publish_reply(payload, properties, result):
    """Publish the reply using a short-lived connection so the consumer I/O stays clean."""
    reply_to = payload.get('reply_to')
    if not reply_to:
        logging.error("No reply_to provided in payload; skipping reply")
        return False

    connection = None
    try:
        connection = _new_blocking_connection()
        channel = connection.channel()
        channel.basic_publish(
            exchange='',
            routing_key=reply_to,
            body=json.dumps(result, ensure_ascii=False),
            properties=pika.BasicProperties(
                correlation_id=getattr(properties, 'correlation_id', None),
                content_type='application/json',
                delivery_mode=2,  # persistent
            )
        )
        return True
    except Exception as exc:
        logging.exception("Failed to publish reply to %r: %s", reply_to, exc)
        return False
    finally:
        if connection is not None:
            with suppress(Exception):
                connection.close()


def _execute_translation_task(payload, properties):
    """Runs on a worker thread; does the heavy lifting off the pika I/O thread."""
    content = payload.get('content')
    logging.info("Received content: %r (%s)", content, type(content).__name__)
    target_language = payload.get('target_language')
    src_language = payload.get('src_language')

    logging.info(
        "Task recv: meeting=%s type=%s target=%s",
        payload.get('internalMeetingID'),
        payload.get('type'),
        target_language,
    )

    if not isinstance(content, str):
        logging.error("Invalid content type %s", type(content).__name__)
        result = {
            'error': 'content must be a string',
            'type': payload.get('type'),
            'internalMeetingID': payload.get('internalMeetingID'),
        }
    else:
        try:
            translated = translate_text(content, target_language, src_lang=src_language)
        except Exception as exc:
            logging.exception("Translation failed: %s", exc)
            result = {
                'error': str(exc),
                'type': payload.get('type'),
                'internalMeetingID': payload.get('internalMeetingID'),
            }
        else:
            if translated is None:
                result = {
                    'error': 'translate_text returned None',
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

    if not _publish_reply(payload, properties, result):
        # returning False triggers a NACK+requeue in the consumer
        return False

    logging.info("Finished task for meeting %s", payload.get('internalMeetingID'))
    return True


def _schedule_ack(channel, delivery_tag, *, requeue):
    """Ack/Nack safely from worker threads by scheduling back on pika's I/O thread."""
    action = 'NACK' if requeue else 'ACK'

    def _callback():
        try:
            if requeue:
                channel.basic_nack(delivery_tag=delivery_tag, requeue=True)
            else:
                channel.basic_ack(delivery_tag=delivery_tag)
        except Exception:
            logging.exception("Failed to %s delivery %s", action, delivery_tag)

    try:
        channel.connection.add_callback_threadsafe(_callback)
    except Exception:
        logging.exception("Failed to schedule %s for delivery %s", action, delivery_tag)


def handle_task(ch, method, properties, body):
    """Pika consumer callback – fast handoff to the threadpool, keep I/O thread free."""
    try:
        payload = json.loads(body)
    except Exception as e:
        logging.exception("Bad JSON payload: %s", e)
        ch.basic_ack(delivery_tag=method.delivery_tag)
        return

    try:
        future = EXECUTOR.submit(_execute_translation_task, payload, properties)
    except Exception:
        logging.exception("Failed to submit translation task to executor")
        _schedule_ack(ch, method.delivery_tag, requeue=True)
        return

    def _on_complete(fut):
        try:
            should_ack = fut.result()
        except Exception:
            logging.exception("Translation task crashed; requeueing delivery %s", method.delivery_tag)
            _schedule_ack(ch, method.delivery_tag, requeue=True)
            return

        if should_ack is False:
            _schedule_ack(ch, method.delivery_tag, requeue=True)
        else:
            _schedule_ack(ch, method.delivery_tag, requeue=False)

    future.add_done_callback(_on_complete)


def _consume_loop(connection: pika.BlockingConnection):
    """
    Drive pika I/O manually to keep heartbeats alive while offloading work to threads.
    Exits by raising SystemExit(1) on AMQP connection loss/timeouts so containers restart.
    """
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_IN, durable=True)
    channel.basic_qos(prefetch_count=PREFETCH)
    channel.basic_consume(queue=QUEUE_IN, on_message_callback=handle_task)

    logging.info("Worker consuming queue=%s prefetch=%d (heartbeat active)", QUEUE_IN, PREFETCH)

    try:
        # Manual event loop: this keeps the I/O thread responsive and heartbeats flowing
        while connection.is_open:
            # Process I/O events (deliveries, acks, heartbeats) at most 1s per tick
            connection.process_data_events(time_limit=1)
            # Optional tiny sleep to avoid hot-looping; adjust if needed
            time.sleep(0.01)

        # If we drop out because connection is no longer open, treat as loss
        logging.error("RabbitMQ connection closed unexpectedly; exiting for container restart.")
        raise SystemExit(1)

    except KeyboardInterrupt:
        logging.info("KeyboardInterrupt received; shutting down gracefully.")
        raise SystemExit(0)

    except (
        pika.exceptions.AMQPError,                # base class for AMQP errors
        pika.exceptions.StreamLostError,          # TCP stream lost
        pika.exceptions.AMQPConnectionError,      # connection-level failures
        pika.exceptions.ConnectionClosed,         # generic connection closed
        pika.exceptions.IncompatibleProtocolError # protocol corruption/negotiation failures
    ) as exc:
        logging.error("RabbitMQ connection error: %s; exiting for container restart.", exc)
        raise SystemExit(1)

    except Exception:
        # Any unexpected exception – exit nonzero so the container restarts
        logging.exception("Unexpected failure in consume loop; exiting for container restart.")
        raise SystemExit(1)

    finally:
        with suppress(Exception):
            channel.close()
        with suppress(Exception):
            connection.close()


def main():
    # One shot: connect → consume. If connection is lost, exit(1) and let the container restart.
    try:
        params = _get_conn_params()
        logging.info(
            "Connecting to RabbitMQ host=%s port=%s vhost=%s",
            params.host, params.port, params.virtual_host
        )
        connection = _new_blocking_connection()
    except Exception as exc:
        logging.error("Failed to establish RabbitMQ connection: %s; exiting for container restart.", exc)
        sys.exit(1)

    # Run the non-blocking consume loop (heavy work offloaded to threads)
    try:
        _consume_loop(connection)
    except SystemExit as se:
        # Propagate the intended exit code
        sys.exit(se.code)


if __name__ == '__main__':
    main()
