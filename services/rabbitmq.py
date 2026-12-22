import os
import pika


RBBT_USR = os.getenv("RBBT_USR", "guest")
RBBT_PSW = os.getenv("RBBT_PSW", "guest")
RBBT_IP = os.getenv("RBBT_IP", "rabbitmq")
IN_QUEUE = os.getenv("IN_QUEUE", "video_filename2")
LOG_QUEUE = os.getenv("LOG_QUEUE", "logs")


def get_rabbitmq_channel():
    credentials = pika.PlainCredentials(RBBT_USR, RBBT_PSW)
    parameters = pika.ConnectionParameters(
        host=RBBT_IP,
        port=5672,
        virtual_host="/",
        credentials=credentials,
        heartbeat=60,
        blocked_connection_timeout=30,
    )
    connection = pika.BlockingConnection(parameters)
    channel = connection.channel()
    channel.queue_declare(queue=IN_QUEUE, durable=False)
    channel.queue_declare(queue=LOG_QUEUE, durable=False)
    return connection, channel
