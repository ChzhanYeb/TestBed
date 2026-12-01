import yaml
import os

def read_yaml(file_path):
    """
    读取YAML文件
        :param file_path: YAML文件路径
        :return: 解析后的字典/列表
    """
    try:
        with open(file_path,"r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"YAML文件不存在：{file_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"YAML格式解析错误：{file_path}，错误详情：{e}")

def read_config(env="test"):
    """
    读取多环境配置
        :param env: 环境名（dev/test/prod），默认test
        :return: 指定环境的配置字典
    """
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config/config.yaml")
    config_data = read_yaml(config_path)
    if env not in config_data:
        raise ValueError(f"不支持的环境：{env}，可选环境：dev/test/prod")
    return config_data[env]


if __name__ == "__main__":
    test_data = read_yaml("../data/test_login.yaml")
    print(test_data)
    dev_config = read_config("dev")
    print(f"开发环境数据库地址：{dev_config['db']['host']}")