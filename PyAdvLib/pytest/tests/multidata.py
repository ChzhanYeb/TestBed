"""
    参数化基础示例：登录多场景验证
"""

import pytest
import test_login

# 定义测试数据：(用户名, 密码, 预期状态码, 预期提示语)
test_login_data = [
    ("admin", "123456", 200, "登录成功"),  # 场景1：正确账号
    ("admin", "654321", 401, "用户名或密码错误"),  # 场景2：错误密码
    ("", "123456", 400, "用户名不能为空"),  # 场景3：空用户名
    ("test", "123456", 401, "用户名或密码错误"),  # 场景4：不存在的账号
]


# 参数化装饰器：(参数名, 测试数据)
@pytest.mark.parametrize("username, password, expected_code, expected_msg", test_login_data)
def test_login_param(username,password,expected_code,expected_msg):
    # 执行登录函数
    result = test_login.login(username, password)
    # 断言状态码和提示语
    assert result["code"] == expected_code, f"场景：{username}/{password}，状态码错误"
    assert result["msg"] == expected_msg, f"场景：{username}/{password}，提示语错误"


"""
    多组参数组合：笛卡尔积
"""

# 第一组参数：用户名列表
@pytest.mark.parametrize("username", ["admin","test"])
# 第二组参数：密码列表
@pytest.mark.parametrize("password", ["123456","23456"])
def test_login_combine(username,password):
    # print(f"\n测试组合：用户名={username}，密码={password}")
    result = test_login.login(username, password)
    if username == "admin" and password == "123456":
        assert result["code"] == 200
    else:
        assert result["code"] == 401