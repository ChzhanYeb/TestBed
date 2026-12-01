"""
    登录模块测试用例（带标记）

    执行语句如下：
        # 只执行冒烟用例（上线前必跑）
        pytest -m smoke

        # 执行冒烟 或 异常用例
        pytest -m "smoke or exception"

        # 执行冒烟 且 普通用例（多标记用例）
        pytest -m "smoke and normal"
"""
import pytest


# 模拟登录函数
def login(username, password):
    if username == "admin" and password == "123456":
        return {"code": 200, "msg": "登录成功"}
    elif username == "":
        return {"code": 400, "msg": "用户名不能为空"}
    else:
        return {"code": 401, "msg": "用户名或密码错误"}

# 冒烟用例：正确账号密码登录（核心流程）
@pytest.mark.smoke
def test_login_success():
    result = login("admin", "123456")
    assert result["code"] == 200, "正确账号登录失败"
    assert result["msg"] == "登录成功", "登录提示语错误"

# 普通用例：错误密码登录
@pytest.mark.normal
def test_login_wrong_pwd():
    result = login("admin", "654321")
    assert result["code"] == 401, "错误密码登录状态码错误"

# 异常用例：空用户名登录
@pytest.mark.exception
def test_login_empty_username():
    result = login("", "123456")
    assert result["code"] == 400, "空用户名登录状态码错误"

# 多标记：同时属于冒烟和普通用例
@pytest.mark.smoke
@pytest.mark.normal
def test_login_remember_pwd():
    # 模拟记住密码功能
    assert True, "记住密码功能正常"
