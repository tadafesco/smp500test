"""Desktop notification handling with fallback to console output."""

import logging

logger = logging.getLogger("dca_optimizer")


def send_notification(title, message, config=None, timeout=10):
    """Send a desktop notification, falling back to console if unavailable."""
    if config and not config.get("notify_enabled", True):
        logger.info(f"Notification suppressed: {title} - {message}")
        return

    try:
        from plyer import notification
        notification.notify(
            title=title,
            message=message,
            app_name="SP500 DCA Optimizer",
            timeout=timeout,
        )
        logger.info(f"Notification sent: {title}")
    except Exception as e:
        # Fallback to console output
        print(f"\n{'=' * 50}")
        print(f"  [ALERT] {title}")
        print(f"  {message}")
        print(f"{'=' * 50}\n")
        logger.info(f"Console notification (plyer unavailable: {e}): {title}")
