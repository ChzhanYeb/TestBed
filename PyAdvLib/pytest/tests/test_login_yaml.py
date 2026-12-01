import os
import pytest
from utils.yaml_util import read_yaml
from tests.test_login import login
from config.log_config import logger

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "test_login.yaml")

# 读取YAML测试数据
login_data = read_yaml(DATA_FILE)
# 将YAML字典转换为参数化所需的列表格式
test_data_list = [
    (
        login_data["login_success"]["username"],
        login_data["login_success"]["password"],
        login_data["login_success"]["expected_code"],
        login_data["login_success"]["expected_msg"]
    ),
    (
        login_data["login_wrong_pwd"]["username"],
        login_data["login_wrong_pwd"]["password"],
        login_data["login_wrong_pwd"]["expected_code"],
        login_data["login_wrong_pwd"]["expected_msg"]
    ),
    (
        login_data["login_empty_user"]["username"],
        login_data["login_empty_user"]["password"],
        login_data["login_empty_user"]["expected_code"],
        login_data["login_empty_user"]["expected_msg"]
    )
]

# 参数化：使用 yaml 数据
@pytest.mark.parametrize("username, password, expected_code, expected_msg", test_data_list)
def test_login_yaml(username, password, expected_code, expected_msg):
    result  = login(username,password)
    # 断言
    assert result["code"] == expected_code, f"场景：{username}/{password} 状态码错误"
    assert result["msg"] == expected_msg, f"场景：{username}/{password} 提示语错误"

@pytest.mark.parametrize("username, password, expected_code, expected_msg", test_data_list)
def test_login_yaml(username, password, expected_code, expected_msg):
    # 记录测试场景（INFO 级别）
    logger.info(f"开始执行登录测试场景：用户名={username}，密码={password}")

    try:
        # 执行登录函数
        result = login(username, password)
        logger.debug(f"登录接口返回结果：{result}")  # DEBUG级别：详细返回值

        assert result["code"] == expected_code
        assert result["msg"] == expected_msg
        logger.info(f"登录测试场景通过：用户名={username}")

    except AssertionError as e:
        logger.error(f"登录测试场景失败：{e}")
        raise # 重新抛出异常，保证pytest捕获失败