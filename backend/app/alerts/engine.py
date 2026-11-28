import logging
import smtplib
from email.mime.text import MIMEText
from typing import Any, Dict, Optional
import requests

logger = logging.getLogger("cyphercorp.alerts")


def send_slack_webhook(webhook_url: str, message: str) -> bool:
    """Send formatted alert notification to Slack webhook channel."""
    try:
        payload = {"text": f"🚨 *[CypherCorp Alert Engine]*\n{message}"}
        resp = requests.post(webhook_url, json=payload, timeout=5)
        return resp.status_code == 200
    except Exception as exc:
        logger.error(f"[Alert Engine] Slack webhook delivery failed: {exc}")
        return False


def send_email_alert(
    smtp_server: str,
    smtp_port: int,
    sender_email: str,
    sender_password: str,
    recipient_email: str,
    subject: str,
    body: str,
) -> bool:
    """Send alert notification email via SMTP."""
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender_email
        msg["To"] = recipient_email

        with smtplib.SMTP(smtp_server, smtp_port, timeout=5) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, [recipient_email], msg.as_string())
        return True
    except Exception as exc:
        logger.error(f"[Alert Engine] SMTP email delivery failed: {exc}")
        return False


def evaluate_threshold_breach(current_value: float, threshold: float, condition: str = ">") -> bool:
    """Evaluate whether metric value breaches threshold limit."""
    if condition == ">":
        return current_value > threshold
    elif condition == ">=":
        return current_value >= threshold
    elif condition == "<":
        return current_value < threshold
    elif condition == "<=":
        return current_value <= threshold
    elif condition in ["==", "="]:
        return current_value == threshold
    return False


def fire_threshold_alert(
    rule_name: str,
    metric_name: str,
    current_value: float,
    threshold: float,
    condition: str = ">",
    channel: str = "log",
    webhook_url: Optional[str] = None,
    email_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fire threshold alert across configured notification delivery channels
    (Slack Webhook, Email SMTP, or System Logging).
    """
    is_breached = evaluate_threshold_breach(current_value, threshold, condition)
    if not is_breached:
        return {"alert_fired": False, "reason": "Threshold condition not met"}

    msg_str = f"ALERT BREACH: {metric_name} ({current_value}) {condition} {threshold} in rule '{rule_name}'"

    delivery_status = {"log": True}

    if channel in ["slack", "webhook"] and webhook_url:
        delivery_status["slack"] = send_slack_webhook(webhook_url, msg_str)

    if channel == "email" and email_config:
        delivery_status["email"] = send_email_alert(
            smtp_server=email_config.get("smtp_server", "smtp.gmail.com"),
            smtp_port=email_config.get("smtp_port", 587),
            sender_email=email_config.get("sender_email", ""),
            sender_password=email_config.get("sender_password", ""),
            recipient_email=email_config.get("recipient_email", ""),
            subject=f"[CypherCorp Alert] {rule_name}",
            body=msg_str,
        )

    logger.warning(f"[Alert Engine] {msg_str}")

    return {
        "alert_fired": True,
        "rule_name": rule_name,
        "metric_name": metric_name,
        "current_value": current_value,
        "threshold": threshold,
        "condition": condition,
        "message": msg_str,
        "channel": channel,
        "delivery_status": delivery_status,
    }
