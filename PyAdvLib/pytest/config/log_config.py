import logging
import os
from logging.handlers import RotatingFileHandler

# 日志保存路径（不存在则创建）
log_dir = "./logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

def setup_logger():
    """
    配置日志：同时输出到终端 + 保存到文件
        :return: 配置好的logger对象
    """
    # 1.创建 logger 对象
    logger = logging.getLogger("pytest_auto_test")
    logger.setLevel(logging.DEBUG)  # 全局日志级别（最低级别，保证所有日志都能捕获）
    logger.handlers.clear()         # 避免重复添加处理器

    # 2.定义日志格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 3. 控制台处理器（输出INFO及以上级别）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # 4. 文件处理器（输出DEBUG及以上级别，按大小分割）
    file_handler = RotatingFileHandler(
        filename=os.path.join(log_dir, "auto_test.log"),
        maxBytes=10*1024*1024,  # 单个日志文件最大10MB
        backupCount=5,  # 最多保留5个备份文件
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    # 5. 添加处理器到logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger

# 全局logger对象（所有模块可直接导入使用）
logger = setup_logger()