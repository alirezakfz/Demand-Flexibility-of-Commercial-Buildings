import logging, sys

def get_logger(name="smart-tcl"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    fmt = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"
    h.setFormatter(logging.Formatter(fmt))
    logger.addHandler(h)
    return logger
